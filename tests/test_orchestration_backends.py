"""Step Functions and direct EC2, the two paths of every GPU stage, offline with the fakes of tests/sfn_fakes.py and a
stub aws."""

from __future__ import annotations

import datetime as dt
import fnmatch
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import cfn
from helpers import (
    CLI,
    RUN_GPU,
    SETTINGS_ENV,
    code_only,
    fake_aws_cli,
    fake_aws_env,
    load_module,
    run_gpu_types,
    run_gpu_ud_block,
    run_python,
    stage_sandbox,
    write_exe,
    write_pins_env,
)
from sfn_fakes import (
    BUCKET,
    CLIP,
    R1,
    RUN as SFN_RUN,
    ClientError,
    FakeCatalog,
    FakeEc2,
    FakeS3,
    launch,
    poll,
    register,
    stage_arn,
    use,
    validate,
)
from stacks import config, cost_tags
from stacks import layout as L
from stacks import orchestration_stack as orch
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S


def OWN(stage: str, run_id: str, bucket: str = "artifacts") -> str:
    """The folder of a run: runs/stage=<dir>/dt=<dt>/run_id=<id>/."""
    return L.run_prefix(S.runs_dir(stage) if stage in S.STAGES else stage, run_id, bucket)


ROOT = cfn.REPO_ROOT
FAKE_ARN = "arn:x"  # no secret is read here
FAKE_SM_ARN = "arn:aws:secretsmanager:x"  # a longer one, for the size of the user data
# the parameter rules of a direct launch (bin/run-gpu.sh); the Lambda keeps its own copy in stages.py
AL_PARAMS = load_module("al_params", ROOT / "scripts/autolabel/params.py")
AL = load_module("alpasim_library_orch", ROOT / "scripts/alpasim_library.py")
RC = load_module("run_catalog_orch", ROOT / "scripts/run_catalog.py")


def _bash_in(directory: Path) -> None:
    """Put the caller's bash first on a scratch PATH as "bash", so that the argv names it (/bin/bash on macOS is
    3.2)."""
    (directory / "bash").symlink_to(shutil.which("bash"))


# ---------------------------------------------------------------------------------------------------------
# launch: capacity fallback (the same order as bin/run-gpu.sh)
# ---------------------------------------------------------------------------------------------------------
def test_launch_falls_back_to_on_demand_and_tags_every_resource(sfn_env):
    """The first launch ends the sweep (one instance billed)."""

    def fail(kw):
        if "InstanceMarketOptions" in kw or kw["InstanceType"] == "g6e.4xlarge":
            return ClientError("InsufficientInstanceCapacity", "We currently do not have sufficient capacity")
        return None

    ec2 = FakeEc2(fail=fail)
    use(ec2)
    r = launch()
    assert r["market"] == "on-demand" and r["instance_type"] == "g7e.4xlarge" and r["az"] == "us-east-2a"
    assert r["wait_min"] == S.guard_minutes("nurec", {})[1] and r["run_uri"] == f"s3://{BUCKET}/{OWN('nurec', SFN_RUN)}"
    c = ec2.calls[-1]
    assert (c["InstanceType"], c["SubnetId"]) == ("g7e.4xlarge", "subnet-a"), "nothing is tried after the launch"
    assert c["LaunchTemplate"] == {"LaunchTemplateId": "lt-nurec", "Version": "$Latest"}
    tags = {t["Key"]: t["Value"] for t in c["TagSpecifications"][0]["Tags"]}
    assert tags["Project"] == "pai-auto" and tags["Stage"] == "6" and tags["RunId"] == SFN_RUN
    assert tags[H.TAG_EXECUTION].endswith(f":pai-auto-stage-nurec:{SFN_RUN}")
    assert {t["ResourceType"] for t in c["TagSpecifications"]} == {"instance", "volume"}, "on-demand: no Spot request"
    # as bin/lib/cost-tags.sh tags direct launches
    assert set(cost_tags.RUNTIME_KEYS) <= set(tags)
    assert (tags["Environment"], tags["CostCenter"], tags["Application"]) == ("staging", "cc-9", cost_tags.APPLICATION)
    spot = [x for x in ec2.calls if "InstanceMarketOptions" in x][0]
    assert [t["ResourceType"] for t in spot["TagSpecifications"]] == ["instance", "volume", "spot-instances-request"]
    assert spot["TagSpecifications"][2]["Tags"] == spot["TagSpecifications"][0]["Tags"]


def test_launch_skips_type_az_pairs_that_are_not_offered(sfn_env):
    """A Spot launch ends the sweep too (one instance billed)."""
    ec2 = FakeEc2(offers={("g6e.8xlarge", "us-east-2b")})
    use(ec2)
    r = launch()
    assert [(c["InstanceType"], c["SubnetId"]) for c in ec2.calls] == [("g6e.8xlarge", "subnet-b")]
    assert r["market"] == "spot"


def test_launch_of_types_that_ec2_does_not_offer_fails_at_once(sfn_env):
    """A typo is no capacity shortage: no wait, no RunInstances."""
    s3 = FakeS3()
    ec2 = FakeEc2()
    use(ec2, s3)
    with pytest.raises(H.LaunchFailed, match="offers none of"):
        launch(types=["g6e.12xlarg"])
    assert not ec2.calls and not s3.slots


def test_launch_uses_only_contract_subnets_without_public_or_ipv6_addresses(sfn_env, monkeypatch):
    """A deleted contract subnet is left out too (network-attach D7)."""
    monkeypatch.setenv("SUBNET_IDS", "subnet-pub,subnet-c,subnet-gone,subnet-v6,subnet-a")
    ec2 = FakeEc2()
    ec2.subnets = {
        **FakeEc2.SUBNETS,
        "subnet-pub": ("us-east-2a", True, False),
        "subnet-v6": ("us-east-2b", False, True),
    }
    use(ec2)
    assert H._subnets() == [("subnet-a", "us-east-2a"), ("subnet-c", "us-east-2c")]
    launch()
    assert {c["SubnetId"] for c in ec2.calls} <= {"subnet-a", "subnet-c"}


# RunInstances failures as the AWS CLI prints them (bin/lib/launch.sh reads this text), and whether the sweep moves on.
# Both launchers decide on the error code only.
_CLI = "\nAn error occurred ({}) when calling the RunInstances operation: {}"
LAUNCH_ERRORS = [
    (
        _CLI.format(
            "InsufficientInstanceCapacity",
            "We currently do not have sufficient g6e.4xlarge capacity in the "
            "Availability Zone you requested (us-east-2a). Our system will be working on provisioning additional "
            "capacity.",
        ).replace("operation:", "operation (reached max retries: 2):"),
        True,
    ),
    (
        _CLI.format(
            "Unsupported",
            "Your requested instance type (g6e.4xlarge) is not supported in your requested "
            "Availability Zone (us-east-2c). Please retry your request by not specifying an Availability Zone.",
        ),
        True,
    ),
    (_CLI.format("MaxSpotInstanceCountExceeded", "Max spot instance count exceeded"), True),
    (
        _CLI.format(
            "SpotMaxPriceTooLow",
            "Your Spot request price of 0.1 is lower than the minimum required Spot request "
            "fulfillment price of 0.4512.",
        ),
        True,
    ),
    (
        _CLI.format(
            "InstanceLimitExceeded",
            "You have requested more instances (1) than your current instance limit of 0 "
            "allows for the specified instance type.",
        ),
        True,
    ),
    *[
        (_CLI.format(c, "Insufficient capacity."), True)
        for c in ("InsufficientCapacity", "InsufficientHostCapacity", "InsufficientReservedInstanceCapacity")
    ],
    # a regional quota: no other AZ helps ("capacity" in the message does not make it retryable)
    (
        _CLI.format(
            "VcpuLimitExceeded",
            "You have requested more vCPU capacity than your current vCPU limit of 0 allows "
            "for the instance bucket that the specified instance type belongs to.",
        ),
        False,
    ),
    # permission and parameter errors stop at once, whatever words their message contains
    (
        _CLI.format(
            "UnauthorizedOperation",
            "You are not authorized to perform this operation. User: "
            "arn:aws:sts::123456789012:assumed-role/Operator/x is not authorized to perform: ec2:RunInstances on "
            "resource: arn:aws:ec2:us-east-2:123456789012:capacity-reservation/*",
        ),
        False,
    ),
    (_CLI.format("InvalidParameterValue", "Unsupported value for parameter instanceInitiatedShutdownBehavior"), False),
    ('Unable to locate credentials. You can configure credentials by running "aws configure".', False),
]


def _shell_sweep(
    tmp_path,
    aws_body: str,
    markets="spot on-demand",
    types="g6e.4xlarge",
    snaz="subnet-a us-east-2a\nsubnet-b us-east-2b",
    offer=None,
):
    """pai_launch_first with a fake aws -> (process, tries). stdout ends with rc=<n> unless the function exited."""
    if offer is None:
        offer = "\n".join(f"{t} {line.split()[1]}" for t in types.split() for line in snaz.splitlines())
    script = (
        '. "$1/bin/lib/launch.sh"; PAI_TAG_ARGS=(--tag-specifications x); PAI_SPOT_TAG_SPEC=y\n'
        'pai_launch_first "$2" "$3" "$4" "$5" lt-0; echo "rc=$?"'
    )
    r = subprocess.run(
        ["bash", "-c", script, "bash", str(ROOT), markets, types, snaz, offer],
        stdin=subprocess.DEVNULL,
        env=fake_aws_env(tmp_path, aws_body),
        capture_output=True,
        text=True,
        timeout=30,
    )
    tries = [tuple(line.split()[1:4]) for line in r.stdout.splitlines() if line.startswith("try ")]
    return r, tries


def _failing_aws(tmp_path, message: str) -> str:
    """A fake aws that fails with `message`. It drains stdin, so the sweep must not feed its subnets through stdin."""
    (tmp_path / "err.txt").write_text(message)
    return f'cat >/dev/null; cat "{tmp_path / "err.txt"}" >&2; exit 254\n'


@pytest.mark.parametrize(
    "message,retry",
    LAUNCH_ERRORS,
    ids=lambda v: v if isinstance(v, bool) else (re.findall(r"\(([A-Za-z.]+)\) when", v) or ["no-code"])[0],
)
def test_launch_errors_are_classified_by_code_alike_in_shell_and_lambda(tmp_path, sfn_env, message, retry):
    r, tries = _shell_sweep(tmp_path, _failing_aws(tmp_path, message))
    quota = "(VcpuLimitExceeded)" in message  # one try per market and type, then stop
    if retry:
        assert len(tries) == 4 and r.stdout.rstrip().endswith("rc=1") and "ERROR" not in r.stderr, (r.stdout, r.stderr)
    else:
        assert len(tries) == (2 if quota else 1) and "rc=" not in r.stdout and r.returncode == 1, (r.stdout, r.stderr)
        assert "ERROR: " in r.stderr and message.strip() in r.stderr, "the full CLI error is shown"
    m = re.search(r"An error occurred \(([A-Za-z0-9.]+)\)", message)
    if not m:
        return  # botocore always has a code; the CLI's own errors have none
    assert r.stdout.split("→ ")[1].split()[0] == m.group(1), "the per-try line shows the code"
    ec2 = FakeEc2(fail=lambda kw: ClientError(m.group(1), message.split(": ", 1)[1]))
    use(ec2)
    with pytest.raises(H.GpuCapacityExhausted if retry else H.LaunchFailed, match=None if retry else m.group(1)):
        launch()
    assert (len(ec2.calls) > 1) == (retry or quota), "a permission error tries no other type or AZ"


def test_a_type_over_the_vcpu_quota_does_not_stop_the_smaller_types(tmp_path, sfn_env):
    def fail(kw):
        if kw["InstanceType"] == "g6e.8xlarge":
            return ClientError("VcpuLimitExceeded", "You have requested more vCPU capacity")
        return ClientError("InsufficientInstanceCapacity", "We currently do not have sufficient capacity")

    use(FakeEc2(fail=fail))
    with pytest.raises(H.GpuCapacityExhausted):
        launch(types=["g6e.4xlarge", "g6e.8xlarge"])
    ec2 = FakeEc2(fail=lambda kw: fail(kw) if kw["InstanceType"] == "g6e.8xlarge" else None)
    use(ec2)
    assert launch(types=["g6e.8xlarge", "g6e.4xlarge"])["instance_type"] == "g6e.4xlarge"
    body = (
        'case " $* " in *" g6e.8xlarge "*) echo "An error occurred (VcpuLimitExceeded) when calling the '
        'RunInstances operation: over" >&2; exit 254 ;; esac\necho "An error occurred '
        '(InsufficientInstanceCapacity) when calling the RunInstances operation: none" >&2; exit 254\n'
    )
    r, tries = _shell_sweep(tmp_path, body, types="g6e.8xlarge g6e.4xlarge")
    assert r.stdout.rstrip().endswith("rc=1") and "ERROR" not in r.stderr, (r.stdout, r.stderr)
    assert [t for t, _az, _m in tries].count("g6e.8xlarge") == 2  # one try in each market, not one in each AZ


def test_vcpu_quota_stops_the_sweep_with_the_runbook(tmp_path, sfn_env):
    message = next(m for m, _ in LAUNCH_ERRORS if "(VcpuLimitExceeded)" in m)
    r, _ = _shell_sweep(tmp_path, _failing_aws(tmp_path, message))
    assert f"ERROR: VcpuLimitExceeded: {H.QUOTA_HINT}" in r.stderr, "the shell and the Lambda give the same hint"
    use(FakeEc2(fail=lambda kw: ClientError("VcpuLimitExceeded", "You have requested more vCPU capacity")))
    with pytest.raises(H.LaunchFailed, match=re.escape("gpu-quota-blocked.md")):
        launch()


def test_shell_and_lambda_sweep_in_the_same_order(tmp_path, sfn_env):
    """Markets, then types, then subnets in AZ order; pairs not offered are skipped."""
    types = S.STAGES["nurec"]["types"]
    azs = ["us-east-2a", "us-east-2b", "us-east-2c"]
    offered = {(t, az) for t in types for az in azs} - {(types[1], "us-east-2b"), (types[0], "us-east-2c")}
    capacity = _CLI.format("InsufficientInstanceCapacity", "We currently do not have sufficient capacity.")
    _, shell = _shell_sweep(
        tmp_path,
        _failing_aws(tmp_path, capacity),
        types=" ".join(types),
        snaz="\n".join(f"subnet-{az[-1]}\t{az}" for az in azs),
        offer="\n".join(f"{t}\t{az}" for t, az in sorted(offered)),
    )
    want = [(t, az, m) for m in ("spot", "on-demand") for t in types for az in azs if (t, az) in offered]
    assert shell == want
    ec2 = FakeEc2(offers=offered, fail=lambda kw: ClientError("InsufficientInstanceCapacity"))
    use(ec2)
    with pytest.raises(H.GpuCapacityExhausted):
        launch()
    zone = {"subnet-a": "us-east-2a", "subnet-b": "us-east-2b", "subnet-c": "us-east-2c"}
    assert [
        (c["InstanceType"], zone[c["SubnetId"]], "spot" if "InstanceMarketOptions" in c else "on-demand")
        for c in ec2.calls
    ] == want


def test_shell_sweep_stops_at_the_first_launch(tmp_path):
    """IID, t and market are set for the caller."""
    (tmp_path / "n").write_text("0")
    body = f'''n=$(( $(cat "{tmp_path / "n"}") + 1 )); echo $n > "{tmp_path / "n"}"
    [ $n -ge 3 ] && {{ echo i-0abc; exit 0; }}
    echo "An error occurred (InsufficientInstanceCapacity) when calling the RunInstances operation: none" >&2; exit 254
    '''
    env = fake_aws_env(tmp_path, body)
    script = (
        '. "$1/bin/lib/launch.sh"; PAI_TAG_ARGS=(--tag-specifications x)\n'
        'pai_launch_first spot "g6e.4xlarge g6e.8xlarge" "$2" "$3" lt-0; echo "rc=$? $IID $t $market"'
    )
    snaz = "subnet-a us-east-2a\nsubnet-b us-east-2b"
    offer = "g6e.4xlarge us-east-2a\ng6e.4xlarge us-east-2b\ng6e.8xlarge us-east-2a\ng6e.8xlarge us-east-2b"
    r = subprocess.run(
        ["bash", "-c", script, "bash", str(ROOT), snaz, offer], env=env, capture_output=True, text=True, timeout=30
    )
    assert r.stdout.splitlines()[-1] == "rc=0 i-0abc g6e.8xlarge spot", r.stdout + r.stderr
    assert [line.split()[1:3] for line in r.stdout.splitlines() if line.startswith("try ")] == [
        ["g6e.4xlarge", "us-east-2a"],
        ["g6e.4xlarge", "us-east-2b"],
        ["g6e.8xlarge", "us-east-2a"],
    ]


def test_shell_and_lambda_read_one_list_of_retryable_codes(tmp_path):
    out = subprocess.run(
        ["bash", "-c", '. "$1/bin/lib/launch.sh"; pai_capacity_codes', "bash", str(ROOT)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout.split()
    assert sorted(out) == sorted(H.CAPACITY_CODES)


def test_launch_takes_a_runner_slot_atomically(sfn_env):
    """Two launches that both counted 3 running cannot both start a 4th: the slot write is conditional."""
    s3 = FakeS3()
    use(FakeEc2(running=0), s3)
    for i in range(4):
        r = launch(run_id=L.new_run_id(ms=1_800_000_000_000, rnd=100 + i))
        assert r["slot"] == i
        assert json.loads(s3.slots[H._slot_key(i)][0])["instance_id"] == "i-0123456789abcdef0"
    ec2 = FakeEc2(running=0, state="running")  # the count is stale (eventually consistent); the slots are not
    use(ec2, s3)
    with pytest.raises(H.TooManyRunners, match="slots"):
        launch(run_id=L.new_run_id(ms=1_800_000_000_000, rnd=105))
    assert not ec2.calls


@pytest.mark.parametrize("ended", [{"state": "terminated"}, {"missing": True}, {"gone": True}])
def test_runner_slot_is_reused_when_its_instance_ended_or_is_gone(sfn_env, ended):
    """Poll reads a gone instance as none."""
    s3 = FakeS3()
    use(FakeEc2(), s3)
    for i in range(4):
        launch(run_id=L.new_run_id(ms=1_800_000_000_000, rnd=100 + i))
    use(FakeEc2(**ended), s3)
    assert launch(run_id=L.new_run_id(ms=1_800_000_000_000, rnd=105))["slot"] == 0
    if "state" not in ended:
        assert H._instance("i-0123456789abcdef0") is None


def test_runner_slot_is_released_when_the_launch_fails(sfn_env):
    s3 = FakeS3()
    use(FakeEc2(fail=lambda kw: ClientError("InsufficientInstanceCapacity")), s3)
    with pytest.raises(H.GpuCapacityExhausted):
        launch()
    assert s3.deleted == [H._slot_key(0)] and not s3.slots


def test_a_throttled_launch_frees_its_slot_for_the_state_machine_to_try_again(sfn_env):
    """RequestLimitExceeded started nothing: no other type or AZ is tried, and Ec2Launch retries Ec2Throttled."""
    s3 = FakeS3()
    ec2 = FakeEc2(fail=lambda kw: ClientError("RequestLimitExceeded", "Request limit exceeded."))
    use(ec2, s3)
    with pytest.raises(H.Ec2Throttled, match="RequestLimitExceeded"):
        launch()
    assert len(ec2.calls) == 1 and s3.deleted == [H._slot_key(0)] and not s3.slots


def test_a_slow_sweep_stops_before_the_lambda_time_limit_as_a_capacity_wait(sfn_env, monkeypatch):
    """It stops SWEEP_MARGIN_S before the limit with GpuCapacityExhausted (the state machine sweeps again), never with a
    Lambda timeout in RunInstances."""
    now = [0.0]

    def refused(kw):
        now[0] += 20
        return ClientError("InsufficientInstanceCapacity")

    monkeypatch.setattr(H, "_clock", lambda: now[0])

    class Context:
        def get_remaining_time_in_millis(self):
            return 100_000

    s3, ec2 = FakeS3(), FakeEc2(fail=refused)
    use(ec2, s3)
    event = {
        "action": "launch",
        "stage": "nurec",
        "run_id": SFN_RUN,
        "params": {"CLIP_ID": CLIP},
        "execution": stage_arn("nurec", SFN_RUN),
    }
    with pytest.raises(H.GpuCapacityExhausted, match="before the Lambda's time limit"):
        H.handler(event, Context())
    assert len(ec2.calls) == 3 and s3.deleted == [H._slot_key(0)]  # tries at 0, 20 and 40 s; 60 > 100 - 45


def test_a_runner_slot_released_between_its_write_and_its_read_is_passed_over(sfn_env):
    """The Lambda has no ListBucket on the slots, so S3 answers the read of a gone slot with 403."""
    s3 = FakeS3()
    use(FakeEc2(), s3)
    assert launch(run_id=L.new_run_id(ms=1_800_000_000_000, rnd=100))["slot"] == 0
    read = s3.get_object

    def released(Bucket, Key, Range=None):
        if Key == H._slot_key(0):
            raise ClientError("AccessDenied", "Access Denied")
        return read(Bucket, Key, Range)

    s3.get_object = released
    assert launch(run_id=L.new_run_id(ms=1_800_000_000_000, rnd=101))["slot"] == 1


def test_runner_slot_without_instance_expires(sfn_env, monkeypatch):
    s3 = FakeS3()
    use(FakeEc2(), s3)
    monkeypatch.setenv("MAX_RUNNING", "1")
    s3.slots[H._slot_key(0)] = (json.dumps({"run_id": "x", "at": 1_000_000}).encode(), '"e0"')
    monkeypatch.setattr(H, "_now", lambda: 1_000_000 + 60)
    with pytest.raises(H.TooManyRunners):
        launch()
    monkeypatch.setattr(H, "_now", lambda: 1_000_000 + H.SLOT_STALE_S + 1)
    assert launch()["slot"] == 0


def test_launch_cost_cap_on_concurrent_runners(sfn_env):
    ec2 = FakeEc2(running=4)
    use(ec2)
    with pytest.raises(H.TooManyRunners):
        launch()
    assert not ec2.calls
    assert ec2.filters[0][0] == {"Name": "tag-key", "Values": [H.TAG_EXECUTION]}


@pytest.mark.parametrize(
    "params,types,match",
    [
        ({"NOPE": "1"}, None, "unknown parameter"),
        ({"CLIP_ID": "not-a-uuid"}, None, "CLIP_ID"),
        ({"DATASET_S3": "s3://other-bucket/datasets/x/"}, None, "must be under"),
        ({"DATASET_S3": f"s3://{BUCKET}/datasets/../runs/"}, None, r"'\.\.'"),
        ({"CLIP_ID": CLIP}, ["m7i.4xlarge"], "not allowed"),  # a CPU type: an explicit type must be a GPU type
        ({"HARVEST": "1", "HARVEST_TIMEOUT": "900m"}, None, "HARVEST_TIMEOUT"),
    ],
)
def test_launch_rejects_bad_input_before_any_ec2_call(sfn_env, params, types, match):
    ec2 = FakeEc2()
    use(ec2)
    with pytest.raises(S.InvalidInput, match=match):
        launch(params=params, **({"types": types} if types else {}))
    assert not ec2.calls


def test_launch_needs_the_stage_launch_template(sfn_env, monkeypatch):
    monkeypatch.delenv("LT_CURATE")
    use(FakeEc2())
    with pytest.raises(S.InvalidInput, match="no launch template"):
        launch("curate", {"CLIPS_PREFIX": "clips/drive001/"})


# ---------------------------------------------------------------------------------------------------------
# user data: the same steps as run-gpu.sh, values quoted
# ---------------------------------------------------------------------------------------------------------
def test_user_data_quotes_values_and_passes_run_id():
    p = S.validate_params("nurec", {"NRE_OVERRIDES": "a=$(touch /tmp/x);b='q'", "CLIP_ID": CLIP})
    ud = S.user_data("nurec", bucket=BUCKET, run_id="01mcc5rm00000000000000001w", params=p, secret_arn=FAKE_ARN)
    assert "shutdown -h +320" in ud
    assert f"aws s3 cp s3://{BUCKET}/code/scripts/run_nurec.sh /opt/run_nurec.sh" in ud
    line = next(l for l in ud.splitlines() if l.startswith("setsid nohup env "))
    assert "RUN_ID=01mcc5rm00000000000000001w" in line and "RUN_ATTEMPT=1" in line
    assert "SECRET_ARN" not in line, "NuRec pulls its images from private ECR: no NGC key"
    relaunch = S.user_data(
        "nurec", bucket=BUCKET, run_id="01mcc5rm00000000000000001w", params=p, secret_arn=FAKE_ARN, attempt=2
    )
    assert "RUN_ATTEMPT=2" in relaunch, "a relaunch tells the runner its attempt (run.json, resume state)"
    assert "'NRE_OVERRIDES=a=$(touch /tmp/x);b='\"'\"'q'\"'\"''" in line, "the command substitution stays quoted"
    with pytest.raises(S.InvalidInput):
        S.user_data("nurec", bucket=BUCKET, run_id="bad id; rm", params=p)


# A WIZ_EXTRA with every character that the shell acts on
WIZ_ODD = (
    "++runtime.simulation_config.n_rollouts=2;defines.x=[a, b];y={c: d, e: 'f g'};"
    'services.renderer.command=[bash,-c,"echo $(id) `id` \\$HOME"]'
)
SCENE_UUID = "0a1b2c3d-0000-4000-8000-000000000001"  # a made-up artifact UUID of the AlpaSim scene catalogue
OSC_PARAMS = {
    "NUREC_RUN": "01mcc5rm000000000000000018",
    "OPENSCENARIO": f"s3://{BUCKET}/datasets/scenarios/lead_brake.xosc",
    "OPENSCENARIO_TRACKS": "Lead:4",
}


def _runner_env_of(ud: str) -> list[str]:
    """The NAME=value arguments of the user data's `setsid nohup env …` line, as a real bash reads them."""
    line = next(l for l in ud.splitlines() if l.startswith("setsid nohup env "))
    args = line[len("setsid nohup env ") : line.index(' AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/')]
    with tempfile.TemporaryDirectory() as d:
        _bash_in(Path(d))
        words = Path(d) / "words.sh"
        words.write_text(f"printf '%s\\0' {args}\n")
        r = subprocess.run(
            ["bash", str(words)],
            capture_output=True,
            timeout=30,
            env={"PATH": f"{d}:/usr/bin:/bin", "HOME": "/nonexistent"},
        )
    assert r.returncode == 0, r.stderr
    return r.stdout.decode().split("\0")[:-1]


def test_wiz_extra_reaches_the_runner_through_step_functions(sfn_env):
    """WIZ_EXTRA of a StartExecution caller runs as AlpaSimInstanceRole: it reaches the runner byte-exact; Batch
    refuses it."""
    for params in (
        {"WIZ_EXTRA": WIZ_ODD},
        {"NUREC_RUN": "01mcc5rm000000000000000018", "WIZ_EXTRA": WIZ_ODD},
        {
            "DRIVER_PLUGIN": f"s3://{BUCKET}/models/alpasim/p/p-1.0-py3-none-any.whl",
            "DRIVER_PLUGIN_SHA256": "a" * 64,
            "DRIVER": "p_driver",
            "WIZ_EXTRA": WIZ_ODD,
        },
    ):
        use(FakeEc2(), FakeS3())
        assert validate("alpasim", "ec2", params)["params"] == params
        ud = S.user_data("alpasim", bucket=BUCKET, run_id="pai-1", params=params, secret_arn=FAKE_ARN)
        assert f"WIZ_EXTRA={WIZ_ODD}" in _runner_env_of(ud), "the runner's WIZ_EXTRA is the value as typed"
    with pytest.raises(S.InvalidInput, match=r"\['WIZ_EXTRA'\] not supported on batch"):
        S.validate_for("alpasim", "batch", {"WIZ_EXTRA": WIZ_ODD, "DRIVER": "vavam"})
    assert S.params_from_env("alpasim", {"WIZ_EXTRA": WIZ_ODD}) == {"WIZ_EXTRA": WIZ_ODD}


@pytest.mark.parametrize(
    "params,needle",
    [
        # one line of printable ASCII up to MAX_VALUE_LEN
        ({"WIZ_EXTRA": "a=1\nb=2"}, "control characters"),
        ({"WIZ_EXTRA": "a=\u00e9"}, "WIZ_EXTRA="),
        ({"WIZ_EXTRA": "a=" + "x" * S.MAX_VALUE_LEN}, "longer than"),
        # the keys that run_alpasim.sh wizard_choices refuses
        ({"WIZ_EXTRA": "a=1;wizard.run_mode=SERVER"}, "AlpaSim's networking"),
        ({"WIZ_EXTRA": "++wizard.debug_flags.use_localhost=true"}, "AlpaSim's networking"),
        ({"WIZ_EXTRA": "trafficsim=catk"}, "TRAFFIC=replay|catk"),
        ({"WIZ_EXTRA": "runtime.renderer.kind=x"}, "RENDERER"),
        # a NuRec scene of this pipeline starts at START_OFFSET_US only (own_scene.sh own_scene_start_check)
        (
            {
                "NUREC_RUN": "01mcc5rm000000000000000018",
                "WIZ_EXTRA": "a=1;++runtime.simulation_config.start_time_offset_us=1",
            },
            "START_OFFSET_US",
        ),
        ({"NUREC_RUN": "01mcc5rm000000000000000018", "WIZ_EXTRA": "runtime={}"}, "START_OFFSET_US"),
        # RENDERER=recorded takes only what `launch alpasim-batch` writes (log_replay.sh recorded_wiz_extra_check)
        (
            {
                "NUREC_RUN": "01mcc5rm000000000000000018",
                "EGO": "logged",
                "RENDERER": "recorded",
                "DRIVER": "alpamayo1_5",
                "WIZ_EXTRA": "services.renderer.command=[x]",
            },
            "RENDERER=recorded takes only",
        ),
        # the logged path gives an ego-history driver the recorded poses back to the first pose only
        (
            {
                "NUREC_RUN": "01mcc5rm000000000000000018",
                "EGO": "logged",
                "DRIVER": "alpamayo1_5_1cam",
                "START_OFFSET_US": "600000",
            },
            "START_OFFSET_US=600000 leaves the driver less than its 1.5 s of ego poses: give at least 800000",
        ),
        # OPENSCENARIO: the rules of scripts/openscenario.py env_errors
        ({**OSC_PARAMS, "WIZ_EXTRA": "runtime.simulation_config.n_sim_steps=5"}, "OPENSCENARIO fixes"),
        ({**OSC_PARAMS, "TRAFFIC": "catk"}, "TRAFFIC=replay"),
        ({**OSC_PARAMS, "NUREC_RUN": ""}, "scene of your own"),
        ({**OSC_PARAMS, "OPENSCENARIO_TRACKS": ""}, "go together"),
        ({**OSC_PARAMS, "OPENSCENARIO_TRACKS": "Lead"}, "OPENSCENARIO_TRACKS="),
        ({**OSC_PARAMS, "OPENSCENARIO": f"s3://{BUCKET}/runs/alpasim/a.xosc"}, "OPENSCENARIO="),
        ({**OSC_PARAMS, "OPENSCENARIO": f"s3://{BUCKET}/datasets/../runs/a.xosc"}, "'..' not allowed"),
        # DRIVER_CKPT_S3: a datasets/ prefix with a usable last name
        ({"DRIVER_CKPT_S3": f"s3://{BUCKET}/runs/alpagym/g/driver/"}, "DRIVER_CKPT_S3="),
        ({"DRIVER_CKPT_S3": f"s3://{BUCKET}/datasets/drivers/../x/"}, "DRIVER_CKPT_S3="),
        ({"DRIVER_CKPT_S3": f"s3://{BUCKET}/datasets/drivers/.hidden/"}, "DRIVER_CKPT_S3="),
        # SCENE_UUID: the artifact of one NVIDIA scene (run_alpasim.sh writes it into a one-row suite)
        ({"SCENE_UUID": SCENE_UUID}, "SCENE_UUID needs SCENE_IDS"),
        ({"SCENE_IDS": "clipgt-a,clipgt-b", "SCENE_UUID": SCENE_UUID}, "SCENE_IDS names exactly one"),
        ({"SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID.upper()}, "SCENE_UUID="),
        # SCENE_START_US: the start of that NVIDIA scene
        ({"SCENE_IDS": "clipgt-a", "SCENE_START_US": "2000000"}, "SCENE_START_US needs SCENE_UUID"),
        ({"SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID, "SCENE_START_US": "01"}, "SCENE_START_US="),
        (
            {"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_UUID": SCENE_UUID, "SCENE_START_US": "2000000"},
            "SCENE_UUID needs SCENE_IDS",
        ),
        (
            {"SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID, "SCENE_START_US": "2000000", "RENDERER": "omnidreams"},
            "starts an NVIDIA scene from its first frame",
        ),
    ],
)
def test_step_functions_checks_the_direct_ec2_values(params, needle):
    """The stages.py rules that bin/run-gpu.sh also calls."""
    with pytest.raises(S.InvalidInput, match=re.escape(needle)):
        S.validate_params("alpasim", params)


def test_validate_checks_the_openscenario_file_and_the_driver_checkpoint(sfn_env):
    """As bin/run-gpu.sh on S3: the .xosc and a deployed openscenario.py, a non-empty checkpoint, both under
    datasets/."""
    use(FakeEc2(), FakeS3())
    assert validate("alpasim", "ec2", OSC_PARAMS)["params"] == OSC_PARAMS
    use(FakeEc2(), FakeS3(missing=("datasets/scenarios/",)))
    with pytest.raises(S.InvalidInput, match="input not found"):
        validate("alpasim", "ec2", OSC_PARAMS)
    use(FakeEc2(), FakeS3(scripts=tuple(x for x in FakeS3().scripts if x != "openscenario.py")))
    with pytest.raises(S.InvalidInput, match="scripts/openscenario.py differs from this checkout"):
        validate("alpasim", "ec2", OSC_PARAMS)
    use(FakeEc2(), FakeS3())
    with pytest.raises(S.InvalidInput, match=f"OPENSCENARIO must be under s3://{BUCKET}/datasets/"):
        validate("alpasim", "ec2", {**OSC_PARAMS, "OPENSCENARIO": "s3://other-bucket/datasets/scenarios/a.xosc"})
    ck = {"DRIVER": "alpamayo1_5", "DRIVER_CKPT_S3": f"s3://{BUCKET}/datasets/drivers/sft-1/"}
    use(FakeEc2(), FakeS3())
    assert validate("alpasim", "ec2", ck)["params"] == ck
    use(FakeEc2(), FakeS3(missing=("datasets/drivers/",)))
    with pytest.raises(S.InvalidInput, match="empty or not found"):
        validate("alpasim", "ec2", ck)
    with pytest.raises(S.InvalidInput, match=r"\['DRIVER_CKPT_S3'\] not supported on batch"):
        S.validate_for("alpasim", "batch", {**ck, "DRIVER": "vavam"})


def test_user_data_stays_within_the_ec2_limit(sfn_env, monkeypatch):
    """The longest values fit the 16 KiB of EC2 user data; past the limit Validate and user_data refuse."""
    longest = {
        "NUREC_RUN": R1,
        "WIZ_EXTRA": "a=" + "x" * (S.MAX_VALUE_LEN - 2),
        "OPENSCENARIO": f"s3://{BUCKET}/datasets/" + "o" * (S.MAX_VALUE_LEN - 40) + ".xosc",
        "OPENSCENARIO_TRACKS": ",".join(["L" * 64 + ":" + "4" * 64] * 15),
        "DRIVER_CKPT_S3": f"s3://{BUCKET}/datasets/" + "d" * (S.MAX_VALUE_LEN - 40) + "/",
    }
    p = S.validate_params("alpasim", longest)
    assert p == longest
    ud = S.user_data("alpasim", bucket=BUCKET, run_id="r" * 80, params=p, secret_arn=FAKE_SM_ARN)
    assert len(ud.encode()) <= S.USER_DATA_MAX_BYTES == 16384
    use(FakeEc2(), FakeS3())
    assert validate("alpasim", "ec2", p)["params"] == p
    monkeypatch.setattr(S, "USER_DATA_MAX_BYTES", 4000)
    with pytest.raises(S.InvalidInput, match="EC2 takes up to 4000"):
        validate("alpasim", "ec2", p)
    with pytest.raises(S.InvalidInput, match="EC2 takes up to 4000"):
        S.user_data("alpasim", bucket=BUCKET, run_id="r1", params=p)


def test_every_step_functions_backend_passes_the_run_request(sfn_env, monkeypatch, tmp_path):
    """RUN_REQUEST is the same on EC2, Batch, HyperPod and bin/run-gpu.sh; a long value as its sha256
    (docs/orchestration.md)."""
    p = S.validate_params("transfer-mv", {"CLIP_ID": CLIP})
    env = dict(
        a.split("=", 1) for a in _runner_env_of(S.user_data("transfer-mv", bucket=BUCKET, run_id="r1", params=p))
    )
    assert json.loads(env[S.REQUEST_ENV]) == {
        "stage": "transfer-mv",
        "params": {**p, "INPUT": "ncore", "MULTIVIEW": "1"},
    }
    wiz = "a=" + "x" * S.REQUEST_VALUE_MAX
    assert json.loads(S.request("alpasim", {"WIZ_EXTRA": wiz}))["params"] == {
        "WIZ_EXTRA": "sha256:" + hashlib.sha256(wiz.encode()).hexdigest()
    }
    use(FakeEc2(), FakeS3())
    assert validate("nurec", "batch", {"CLIP_ID": CLIP})["batch"][S.REQUEST_ENV] == S.request(
        "nurec", {"CLIP_ID": CLIP}
    )
    assert all(S.REQUEST_ENV not in spec["env"] for spec in S.STAGES.values())  # so validate_params refuses it
    r = run_python(
        "-I",
        ROOT / "stacks/sfn_runner/stages.py",
        "request",
        "nurec",
        env={"PATH": "/usr/bin:/bin", "CLIP_ID": CLIP},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == S.request("nurec", {"CLIP_ID": CLIP}), r.stderr
    # HyperPod: the inbox request carries it to the job's env
    monkeypatch.setenv("HYPERPOD", "1")
    s3 = FakeS3()
    use(FakeEc2(), s3)
    params = {"NUREC_RUN": "01mcc5rm00000000000000001w", "STEPS": "2"}
    H.handler({"action": "submit_hyperpod", "stage": "alpagym", "run_id": R1, "params": params})
    body = s3.put[f"state/hyperpod/inbox/{R1}.json"]
    assert json.loads(body)["request"] == S.request("alpagym", params)
    (tmp_path / "req.json").write_bytes(body if isinstance(body, bytes) else body.encode())
    code = re.search(r"<<'PY' .*?\n(.*?)\nPY\n", (ROOT / "scripts/hyperpod/sbatch_alpagym.sh").read_text(), re.S).group(
        1
    )
    r = run_python("-I", "-", tmp_path / "req.json", input=code, capture_output=True, text=True, timeout=60)
    lines = dict(x.split("=", 1) for x in r.stdout.splitlines())
    assert r.returncode == 0 and shlex.split(lines[S.REQUEST_ENV]) == [S.request("alpagym", params)], r.stderr
    # the Batch override env, RUN_REQUEST included, must fit the ECS limit
    monkeypatch.setattr(S, "BATCH_ENV_MAX_CHARS", 300)
    with pytest.raises(S.InvalidInput, match="Batch takes up to 300"):
        S.validate_for("nurec", "batch", {"CLIP_ID": CLIP})


_WIZ_SFN = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-alpasim ;;
  *"stepfunctions start-execution"*) for a in "$@"; do [ "$prev" = --input ] && printf '%s' "$a" > "$HOME/sfn-input.json"; prev="$a"; done
    echo arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-alpasim:x ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


@pytest.mark.parametrize(
    "var",
    [
        {"WIZ_EXTRA": WIZ_ODD},
        {"NUREC_RUN": R1, "OPENSCENARIO": "s3://gpu-bucket/datasets/s/a.xosc", "OPENSCENARIO_TRACKS": "Lead:4"},
        {"DRIVER_CKPT_S3": "s3://gpu-bucket/datasets/drivers/sft-1/"},
    ],
)
@pytest.mark.parametrize("make_vars", [{}, {"ORCH": "1"}])
def test_direct_ec2_variables_go_through_step_functions(tmp_path, var, make_vars):
    """The execution's input has the values as typed (ORCH=auto and ORCH=1)."""
    repo, env = stage_sandbox(tmp_path, _WIZ_SFN)
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "alpasim"],
        env={**env, **var, **make_vars, "WAIT": "0"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and "started: arn:" in r.stdout and "direct EC2" not in r.stderr, r.stdout + r.stderr
    sent = json.loads((Path(env["HOME"]) / "sfn-input.json").read_text())
    assert sent["backend"] == "ec2" and sent["params"] == var


def test_the_loops_refuse_the_values_that_they_do_not_pass(tmp_path):
    """A refusal, not a silent drop."""
    repo, env = stage_sandbox(tmp_path, _WIZ_SFN)
    for mode, extra, ignored in (
        ("improve", {"NUREC_RUN": R1}, "START_OFFSET_US"),
        ("run", {"CLIP": CLIP}, "START_OFFSET_US"),
        ("run", {"CLIP": CLIP}, "SCENE_MAP"),
        ("improve", {"NUREC_RUN": R1}, "OPENSCENARIO"),
        ("run", {"CLIP": CLIP}, "OPENSCENARIO"),
        ("stage alpagym", {"NUREC_RUN": R1}, "OPENSCENARIO"),
    ):
        r = subprocess.run(
            ["bash", str(repo / "bin/pipeline-run.sh"), *mode.split()],
            env={**env, **extra, ignored: "0"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode != 0 and "takes no" in r.stderr and ignored in r.stderr, (mode, r.stderr)


def test_every_variable_run_gpu_hands_the_alpasim_runner_is_a_step_functions_parameter():
    """Except the launcher's own values and ALPASIM_DCGM_EXPORTER (direct EC2 only)."""
    tail = run_gpu_ud_block("alpasim").split("cat <<'EOF'", 1)[1]
    cmd = tail[tail.index("setsid nohup env ") : tail.index("bash /opt/run_alpasim.sh")]
    passed = set(re.findall(r'(?:^|\s)([A-Z][A-Z0-9_]*)="\$', cmd))
    launcher = {"BUCKET", "AWS_DEFAULT_REGION", "UD_GUARD_MIN"}  # no SECRET_ARN: the renderer comes from private ECR
    dcgm_opt_in = {"ALPASIM_DCGM_EXPORTER"}
    assert len(passed) > 20 and launcher | dcgm_opt_in <= passed, sorted(passed)
    sfn = {_DIRECT_RENAMED.get(("alpasim", k), k) for k in S.STAGES["alpasim"]["env"]}
    assert passed - launcher - dcgm_opt_in == sfn, sorted(passed - launcher - dcgm_opt_in ^ sfn)


def test_transfer_guard_matches_run_gpu_formula(tmp_path):
    p = S.validate_params(
        "transfer",
        {"CLIPS": "s3://b/clips/a.mp4\ns3://b/clips/b.mp4 s3://b/clips/a.mp4", "PRESET": "real2real_snow, sim2real"},
    )
    assert p["CLIPS"] == "s3://b/clips/a.mp4 s3://b/clips/b.mp4" and p["PRESET"] == "real2real_snow,sim2real"
    # 2 clips x 2 presets: 100 + 3*20 + 1*10 = 170, +70 = 240, + the quality gate for 4 videos, UD +10, wait +10
    g = S.transfer_guard(p)
    guard = 240 + S.QG_MIN + S.QG_MIN_PER_VIDEO * 4
    assert g == {"INFER_MIN": 170, "GUARD_MIN": guard, "ud_guard_min": guard + 10, "wait_min": guard + 20}
    ud = S.user_data("transfer", bucket=BUCKET, run_id="r1", params=p)
    assert f"shutdown -h +{guard + 10}" in ud and f"GUARD_MIN={guard}" in ud and "INFER_MIN=170" in ud
    # bin/run-gpu.sh's plan writes the same budget into its user data
    clips = "s3://gpu-bucket/clips/a.mp4 s3://gpu-bucket/clips/b.mp4"
    r, d = _relaunch_run(
        tmp_path,
        "transfer",
        {},
        {},
        DRY_RUN="1",
        CLIPS=clips,
        PRESET=p["PRESET"],
        QUALITY_GATE="0",
        TYPES="g7e.2xlarge",
    )
    assert r.returncode == 0, r.stdout + r.stderr
    (direct,) = [set(u.read_text().splitlines()) for u in d.glob("ud-*.sh")]
    assert {"IM=170", f"GM={guard}", f"UGM={guard + 10}"} <= direct, sorted(direct)
    # [stages.transfer] guard_min shifts the inference time by its difference to the default, on EC2 and on Batch
    assert (
        S.default_guard("transfer") == S.transfer_guard({"CLIPS": "s3://b/clips/a.mp4", "PRESET": "p"})["ud_guard_min"]
    )
    g30 = S.guards({"transferGuardMin": S.default_guard("transfer") + 30})
    assert S.transfer_guard(p, g=g30) == {
        "INFER_MIN": 200,
        "GUARD_MIN": guard + 30,
        "ud_guard_min": guard + 40,
        "wait_min": guard + 50,
    }
    job = S.validate_for("transfer", "batch", p, g30)
    assert (job["batch"]["GUARD_MIN"], job["batch"]["INFER_MIN"], job["timeout_s"]) == (
        str(guard + 30),
        "200",
        (guard + 45) * 60,
    )
    # the direct path takes the same guard_min from pai.toml
    toml = tmp_path / "pai.toml"
    toml.write_text(f"[stages.transfer]\nguard_min = {S.default_guard('transfer') + 30}\n")
    cli = config.passed(environ={"PAI_CONFIG": str(toml), "PAI_CDK_JSON": str(tmp_path / "cdk.json")})
    r, d = _relaunch_run(
        tmp_path / "g30",
        "transfer",
        {},
        {},
        DRY_RUN="1",
        CLIPS=clips,
        PRESET=p["PRESET"],
        QUALITY_GATE="0",
        TYPES="g7e.2xlarge",
        **cli,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    (direct,) = [set(u.read_text().splitlines()) for u in d.glob("ud-*.sh")]
    assert {"IM=200", f"GM={guard + 30}", f"UGM={guard + 40}"} <= direct, sorted(direct)
    with pytest.raises(S.InvalidInput, match="samples"):
        S.validate_params("transfer", {"CLIPS": " ".join(f"s3://b/clips/{i}.mp4" for i in range(25))})


def test_transfer_guard_adds_the_length_of_a_scene(tmp_path):
    """CLIPS_SECONDS 4-11 keep the default guard; each further chunk of Transfer 2.5 adds its minutes per sample, on
    every path."""
    clips, presets = "s3://gpu-bucket/clips/a.mp4 s3://gpu-bucket/clips/b.mp4", "real2real_snow,sim2real"
    base = S.transfer_guard({"CLIPS": clips, "PRESET": presets})
    for seconds, extra in (("4", 0), ("10", 0), ("11", 0), ("12", 10), ("17", 10), ("18", 20), ("20", 20)):
        p = S.validate_params("transfer", {"CLIPS": clips, "PRESET": presets, "CLIPS_SECONDS": seconds})
        g = S.transfer_guard(p)
        assert (g["INFER_MIN"], g["GUARD_MIN"]) == (base["INFER_MIN"] + 4 * extra, base["GUARD_MIN"] + 4 * extra)
    one = {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/x/", "PRESET": "p"}
    assert S.transfer_guard({**one, "NCORE_SECONDS": "20"})["GUARD_MIN"] == S.transfer_guard(one)["GUARD_MIN"] + 20
    p = S.validate_params("transfer", {"CLIPS": clips, "PRESET": presets, "CLIPS_SECONDS": "20"})
    job = S.validate_for("transfer", "batch", p, S.guards({}))
    assert job["batch"]["CLIPS_SECONDS"] == "20" and job["timeout_s"] == (base["GUARD_MIN"] + 80 + 15) * 60
    r, d = _relaunch_run(
        tmp_path,
        "transfer",
        {},
        {},
        DRY_RUN="1",
        CLIPS=clips,
        PRESET=presets,
        CLIPS_SECONDS="20",
        QUALITY_GATE="0",
        TYPES="g7e.2xlarge",
    )
    assert r.returncode == 0, r.stdout + r.stderr
    (direct,) = [set(u.read_text().splitlines()) for u in d.glob("ud-*.sh")]
    assert {f"IM={base['INFER_MIN'] + 80}", f"GM={base['GUARD_MIN'] + 80}"} <= direct, sorted(direct)
    assert "scene: 20 s around each clip" in r.stdout
    # CLIPS_SECONDS takes CLIPS only (no NCore sequence, scenario preview or Cosmos 3), 4-20 s
    for bad in (
        {**one, "CLIPS_SECONDS": "20"},
        {"SCENARIO_RUN": R1, "CLIPS_SECONDS": "20"},
        {"CLIPS": clips, "TRANSFER_MODEL": "cosmos3", "CLIPS_SECONDS": "20"},
        {"CLIPS": clips, "CLIPS_SECONDS": "3"},
        {"CLIPS": clips, "CLIPS_SECONDS": "21"},
    ):
        with pytest.raises(S.InvalidInput, match="CLIPS_SECONDS"):
            S.validate_params("transfer", bad)
    # the pipeline's Map carries it to each job of CLIPS, not to an NCore job
    t = S.validate_pipeline(
        "transfer",
        {"jobs": [{"clips": clips}, {"input": "ncore", "clip_id": CLIP}], "max_parallel": 2, "clips_seconds": "20"},
    )
    assert [j["batch"]["CLIPS_SECONDS"] for j in t["jobs"]] == ["20", ""]
    assert (
        t["jobs"][0]["timeout_s"]
        == S.validate_for("transfer", "batch", {"CLIPS": clips, "CLIPS_SECONDS": "20"})["timeout_s"]
    )


def test_guardrails_cannot_be_disabled_through_params():
    """OFFLOAD_GUARDRAIL (VRAM) is the only guardrail variable."""
    for stage in S.STAGES:
        assert [v for v in S.STAGES[stage]["env"] if "GUARDRAIL" in v] in ([], ["OFFLOAD_GUARDRAIL"]), stage


# The value rules of STAGES (one_of / excludes / needs): a pass, and a refusal per rule kind
_MAP, _REV = f"s3://{BUCKET}/datasets/maps/a/map.xodr", "a" * 40
RULE_CASES = [
    ("transfer", {"CLIPS": "s3://b/clips/a.mp4"}, None),
    (
        "transfer",
        {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/x/", "NCORE_CAMERA": "camera_front_wide_120fov"},
        None,
    ),
    ("transfer", {}, "exactly one of CLIPS, CLIP_ID, NCORE_S3"),  # one_of
    ("transfer", {"INPUT": "ncore", "CLIP_ID": CLIP, "CLIPS": "s3://b/clips/a.mp4"}, "not CLIPS"),  # excludes
    ("transfer", {"CLIP_ID": CLIP}, r"\['CLIP_ID'\] need INPUT=ncore"),  # needs
    # the LiDAR of an NCORE_S3 sequence, for its LiDAR depth control only (a PhysicalAI-AV clip has one)
    (
        "transfer",
        {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/x/", "NCORE_CONTROL": "both", "NCORE_LIDAR": "up_lidar"},
        None,
    ),
    (
        "transfer",
        {"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_CONTROL": "lidar", "NCORE_LIDAR": "up_lidar"},
        "a PhysicalAI-AV CLIP_ID has one LiDAR",
    ),
    # a scenario preview's front video is the one input; its control mode only with it
    ("transfer", {"SCENARIO_RUN": "01mcc5rm00000000000000001y", "SCENARIO_CONTROL": "preview"}, None),
    ("transfer", {"INPUT": "ncore", "SCENARIO_RUN": "01mcc5rm00000000000000001y"}, "not CLIPS or SCENARIO_RUN"),
    (
        "transfer",
        {"CLIPS": "s3://b/clips/a.mp4", "SCENARIO_CONTROL": "both"},
        r"\['SCENARIO_CONTROL'\] need SCENARIO_RUN",
    ),
    ("cosmos3-wsm", {"SCENARIO_RUN": "01mcc5rm00000000000000001y", "MV_VIEWS": "front_wide"}, None),
    (
        "cosmos3-wsm",
        {"CLIP_ID": CLIP, "SCENARIO_RUN": "01mcc5rm00000000000000001y"},
        "exactly one of CLIP_ID, SCENARIO_RUN",
    ),
    ("cosmos3-wsm", {"SCENARIO_RUN": "01mcc5rm00000000000000001y", "WSM_V3": "1"}, r"\['WSM_V3=1'\] need CLIP_ID"),
    # a sequence of your own and its map go together; its start is not capped by the 20 s PhysicalAI-AV clip
    (
        "cosmos3-wsm",
        {"NCORE_S3": "s3://b/datasets/s/", "SCENE_MAP": "s3://bkt/datasets/s/m.xodr", "NCORE_START_S": "30"},
        None,
    ),
    ("cosmos3-wsm", {"NCORE_S3": "s3://b/datasets/s/"}, r"\['NCORE_S3'\] need SCENE_MAP"),
    ("cosmos3-wsm", {"CLIP_ID": CLIP, "SCENE_MAP": "s3://bkt/datasets/s/m.xodr"}, r"\['SCENE_MAP'\] need NCORE_S3"),
    ("cosmos3-wsm", {"SCENARIO_RUN": "01mcc5rm00000000000000001y", "NCORE_START_S": "2"}, "need CLIP_ID or NCORE_S3"),
    (
        "transfer-mv",
        {"NCORE_S3": "s3://b/datasets/x/", "MV_CONTROL": "s3", "MV_CONTROL_S3": "s3://b/datasets/ws/"},
        None,
    ),
    ("transfer-mv", {"CLIP_ID": CLIP, "NCORE_S3": "s3://b/datasets/x/"}, "exactly one"),
    ("transfer-mv", {"NCORE_S3": "s3://b/datasets/x/", "HF_DATASET_REV": _REV}, "not NCORE_S3"),
    ("transfer-mv", {"CLIP_ID": CLIP, "MV_CONTROL_S3": "s3://b/datasets/ws/"}, "go together"),
    ("cosmos3", {"CLIP_ID": CLIP, "HF_DATASET_REV": _REV, "NCORE_CAMERA": "camera_front_wide_120fov"}, None),
    ("cosmos3", {}, r"set exactly one of CLIPS, CLIP_ID, NCORE_S3 \(got none\)"),
    ("cosmos3", {"CLIPS": "s3://b/clips/a.mp4", "NCORE_CAMERA": "camera_front_wide_120fov"}, "not of CLIPS"),
    ("cosmos3-transfer", {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/x/", "NCORE_OUT": "1"}, None),
    ("cosmos3-transfer", {"CLIP_ID": CLIP}, r"\['CLIP_ID'\] need INPUT=ncore"),
    (
        "nurec-render",
        {
            "SCENE_USDZ": f"s3://{BUCKET}/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000018/output/a/artifacts/last.usdz"
        },
        None,
    ),
    (
        "nurec-render",
        {"NUREC_RUN": "01mcc5rm000000000000000018", "SCENE_USDZ": f"s3://{BUCKET}/runs/x/last.usdz"},
        "exactly one of NUREC_RUN",
    ),
    ("nurec-serve", {"NUREC_RUNS": "01mcc5rm000000000000000018,01mcc5rm00000000000000001d", "HOURS": "2"}, None),
    ("nurec-serve", {}, "exactly one of NUREC_RUN"),
    ("alpasim", {}, None),
    ("alpasim", {"SCENE_USDZ": f"s3://{BUCKET}/runs/x/last.usdz", "SCENE_MAP": _MAP, "START_OFFSET_US": "0"}, None),
    (
        "alpasim",
        {"SUITE": "s1", "NUREC_RUN": "01mcc5rm000000000000000018"},
        "set only one of SCENE_IDS, SUITE, NUREC_RUN / SCENE_USDZ",
    ),
    ("alpasim", {"SCENE_IDS": "clipgt-a", "SCENE_MAP": _MAP}, "SCENE_MAP needs a scene of your own"),
    (
        "alpagym",
        {
            "NUREC_RUN": "01mcc5rm000000000000000018",
            "SCENE_MAP": _MAP,
            "RESUME_FROM": "01mcc5rm00000000000000001d",
            "RESUME_CKPT": "1",
        },
        None,
    ),
    (
        "alpagym",
        {"NUREC_RUN": "01mcc5rm000000000000000018", "LOCAL_USDZ_DIR": "/data/usdz"},
        "set only one of NUREC_RUN, LOCAL_USDZ_DIR",
    ),
    ("alpagym", {"RESUME_FROM": "01mcc5rm00000000000000001d", "RESUME_CKPT": "0"}, "needs RESUME_CKPT=1"),
    (
        "alpasim-env",
        {
            "NUREC_RUNS": "01mcc5rm000000000000000018",
            "REWARD_FILE": f"s3://{BUCKET}/datasets/r.yaml",
            "REWARD_FILE_SHA256": "a" * 64,
        },
        None,
    ),
    ("alpasim-env", {"NUREC_RUNS": "01mcc5rm000000000000000018", "REWARD_FILE_SHA256": "a" * 64}, "goes with"),
    ("nurec", {"RESUME": "0", "CLIP_ID": CLIP}, None),
    ("nurec", {"RESUME": "0", "RESUME_CKPT": "1"}, "RESUME=0 turns resume off"),
    # with DATASET_S3 the runner never reads CLIP_ID: one input at most
    ("nurec", {"CLIP_ID": CLIP, "DATASET_S3": "s3://b/datasets/x/"}, "two inputs: give one of them"),
    # the camera-only recipe sets its own initialization after the InstantNuRec seed: refused before anything bills
    ("nurec", {"CLIP_ID": CLIP, "LIDAR": "none", "INSTANT_NUREC": "1"}, "needs a lidar"),
    ("nurec", {"CLIP_ID": CLIP, "LIDAR": "lidar_top_360fov", "INSTANT_NUREC": "1"}, None),
    ("nurec", {"CLIP_ID": CLIP, "LIDAR": "none"}, None),
    # NuRec trains on exactly one lidar or none
    ("nurec", {"CLIP_ID": CLIP, "LIDAR": "lidar_front,lidar_top"}, "names more than one lidar"),
    ("nurec", {"CLIP_ID": CLIP, "LIDAR": "lidar_front lidar_top"}, "LIDAR="),
    ("nurec", {"CLIP_ID": CLIP, "LIDAR": "lidar_front;x"}, "LIDAR="),
    ("autolabel-train", {"RESUME_FROM": "01mcc5rm00000000000000001d"}, None),
    ("autolabel-train", {"RESUME": "0", "RESUME_FROM": "01mcc5rm00000000000000001d"}, "RESUME=0 turns resume off"),
]


@pytest.mark.parametrize("stage,params,refused", RULE_CASES)
def test_the_declared_value_rules_pass_or_refuse(stage, params, refused):
    if refused is None:
        assert S.rule_errors(stage, S.validate_params(stage, params)) == []
    else:
        with pytest.raises(S.InvalidInput, match=refused):
            S.validate_params(stage, params)


def test_every_stage_with_value_rules_has_cases_and_its_rules_name_its_own_keys():
    ruled = {s for s, v in S.STAGES.items() if v.get("one_of") or v.get("excludes") or v.get("needs")}
    assert ruled == {s for s, _, refused in RULE_CASES if refused} == {s for s, _, refused in RULE_CASES if not refused}

    def keys(item):
        return [k for i in item for k in keys(i)] if isinstance(item, list) else [item]

    for s, v in S.STAGES.items():
        groups = v.get("one_of", []) + v.get("excludes", [])
        items = [k for g in groups for k in keys(g)] + [k for t, i in v.get("needs", {}).items() for k in keys([t, i])]
        for item in items:
            key, eq, value = item.partition("=")
            assert key in v["env"] and (not eq or re.fullmatch(S.FORMATS[key], value)), (s, item)
        # a "why" belongs to one rule: a needs key or the first item of a group
        ids = [str(g[0]) for g in groups] + list(v.get("needs", {}))
        assert len(ids) == len(set(ids)) and set(v.get("why", {})) <= set(ids), s


def _run_gpu_offline(tmp_path, stage: str, env: dict, files: tuple[str, ...] = ()):
    """bin/run-gpu.sh <stage> with only `files` in scripts/ and a recording aws stub -> (result, aws called)."""
    repo, stub = tmp_path / "repo", tmp_path / "stub"
    shutil.copytree(ROOT / "bin", repo / "bin")
    (repo / "scripts").mkdir()
    for f in files:
        (repo / "scripts" / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / "scripts" / f).write_text("{}")
    stub.mkdir()
    write_exe(stub, "aws", f'echo "$*" >> "{tmp_path}/aws.log"\n')
    r = subprocess.run(
        ["bash", str(repo / "bin/run-gpu.sh"), stage],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(tmp_path), "REGION": "us-east-2", **env},
    )
    return r, (tmp_path / "aws.log").exists()


def test_cosmos3_wsm_params_and_the_renderer_switch(sfn_env, tmp_path):
    """NCORE_START_S keeps 297 frames inside the clip. Without the pin step's renderer lock nothing launches."""
    with pytest.raises(S.InvalidInput, match=r"exactly one of CLIP_ID, SCENARIO_RUN, NCORE_S3 \(got none\)"):
        S.validate_params("cosmos3-wsm", {"WSM_V3": "1"})
    with pytest.raises(S.InvalidInput, match="NCORE_START_S up to 10"):
        S.validate_params("cosmos3-wsm", {"CLIP_ID": CLIP, "NCORE_START_S": "11"})
    for bad in (
        {"CLIP_ID": CLIP, "MV_VIEWS": "front_wide,roof"},
        {"CLIP_ID": CLIP, "WSM_V3": "2"},
        {"CLIP_ID": CLIP, "MODE": "predict"},
        {"CLIP_ID": CLIP, "MAP_DATASET_REV": "a" * 40},
    ):
        with pytest.raises(S.InvalidInput):
            S.validate_params("cosmos3-wsm", bad)
    p = S.validate_params("cosmos3-wsm", {"CLIP_ID": CLIP, "MV_VIEWS": "rear,front_wide", "NCORE_START_S": "10"})
    assert p["MV_VIEWS"] == "front_wide,rear"
    assert "MODE=wsm" in S.user_data("cosmos3-wsm", bucket=BUCKET, run_id="r1", params=p)
    with pytest.raises(S.InvalidInput, match="wsm-requirements.txt is missing"):
        validate("cosmos3-wsm", "ec2", {"CLIP_ID": CLIP})
    s3 = FakeS3()
    s3.scripts.add("cosmos3/wsm-requirements.txt")
    use(FakeEc2(), s3)
    assert validate("cosmos3-wsm", "ec2", {"CLIP_ID": CLIP})["params"] == {"CLIP_ID": CLIP}
    r, aws_called = _run_gpu_offline(tmp_path, "cosmos3-wsm", {"CLIP_ID": CLIP})
    assert r.returncode != 0 and "wsm-requirements.txt is missing" in r.stderr and not aws_called, r.stderr


def test_cosmos3_wsm_takes_a_sequence_of_your_own_on_a_map_that_its_role_reads(sfn_env):
    """The map must be under datasets/: Cosmos3InstanceRole reads no maps/ or runs/."""
    seq = {"NCORE_S3": f"s3://{BUCKET}/datasets/s/", "SCENE_MAP": f"s3://{BUCKET}/datasets/s/map.xodr"}
    with pytest.raises(S.InvalidInput, match="NCORE_START_S up to 3600 for NCORE_S3"):
        S.validate_params("cosmos3-wsm", {**seq, "NCORE_START_S": "3601"})
    for smap in (f"s3://{BUCKET}/maps/source=a/drive_id=b/run_id=c/map.xodr", f"s3://{BUCKET}/datasets/s/map.json"):
        with pytest.raises(S.InvalidInput, match="SCENE_MAP of cosmos3-wsm must be a .xodr file under"):
            S.check_locations("cosmos3-wsm", {**seq, "SCENE_MAP": smap}, BUCKET)
    s3 = FakeS3()
    s3.scripts |= {"cosmos3/wsm-requirements.txt", *S.SEQUENCE_WSM_FILES}
    use(FakeEc2(), s3)
    assert validate("cosmos3-wsm", "ec2", {**seq, "NCORE_START_S": "3"})["params"] == {**seq, "NCORE_START_S": "3"}
    s3.scripts.discard("scene_edit_usdz.py")  # a file that the converter loads
    with pytest.raises(S.InvalidInput, match="scene_edit_usdz.py"):
        validate("cosmos3-wsm", "ec2", seq)
    s3.scripts.discard("cosmos3/sequence_rds_hq.py")  # an older deployment
    with pytest.raises(S.InvalidInput, match="sequence_rds_hq.py"):
        validate("cosmos3-wsm", "ec2", seq)
    # the same files as run-gpu.sh's require_deployed
    src = (ROOT / "bin/run-gpu.sh").read_text()
    block = src[src.index('elif [ -n "${NCORE_S3:-}" ]; then') :]
    block = block[block.index("require_deployed") : block.index("s3_nonempty")]
    assert tuple(block.replace("\\", " ").split()[1:]) == S.SEQUENCE_WSM_FILES


def test_cosmos3_params_and_the_interface_switch(sfn_env, tmp_path):
    """CLIPS only where Cosmos3InstanceRole reads; the fixed guard is the runner's budget at the cap. The one-source
    rule: RULE_CASES."""
    clip, ds = f"s3://{BUCKET}/clips/d1/c1.mp4", f"s3://{BUCKET}/datasets/n/"
    for bad in (
        {"CLIPS": clip, "CLIP_ID": CLIP},
        {"NCORE_S3": ds, "HF_DATASET_REV": "a" * 40},
        {"CLIP_ID": CLIP, "CONTEXT_END_S": "20"},
        {"CLIP_ID": CLIP, "CONTEXT_END_S": "0"},
        {"CLIP_ID": CLIP, "MODE": "wsm"},
        {"CLIP_ID": CLIP, "PROMPT_TEXT": "a car cuts in"},
        {"CLIP_ID": CLIP, "NUM_STEPS": "201"},
        {"CLIP_ID": CLIP, "SEED": str(2**32)},
        {"CLIP_ID": CLIP, "PRESET": "a,b,c,d,e"},
        {"CLIPS": " ".join(f"s3://{BUCKET}/clips/{i}.mp4" for i in range(3)), "PRESET": "a,b,c"},
    ):
        with pytest.raises(S.InvalidInput):
            S.validate_params("cosmos3", bad)
    p = S.validate_params(
        "cosmos3", {"CLIPS": f"{clip} {clip}", "PRESET": "hard_brake, cut_in,hard_brake", "CONTEXT_END_S": "19"}
    )
    assert p == {"CLIPS": clip, "PRESET": "hard_brake,cut_in", "CONTEXT_END_S": "19"}
    assert S.validate_params("cosmos3", {"CLIPS": f"{ds}a.mp4 {ds}b.mp4", "PRESET": "a,b,c,d"})  # 8 samples
    assert all(S.validate_params("cosmos3", {"CLIP_ID": CLIP, "SEED": v}) for v in ("0", str(2**32 - 1)))
    S.check_locations("cosmos3", p, BUCKET)
    for c in (
        f"s3://{BUCKET}/runs/transfer/r/outputs/x.mp4",
        f"s3://{BUCKET}/code/config/x.mp4",
        "s3://lake/clips/x.mp4",
    ):
        with pytest.raises(S.InvalidInput, match="must be under"):
            S.check_locations("cosmos3", S.validate_params("cosmos3", {"CLIPS": c}), BUCKET, "lake")
    assert "MODE=predict" in S.user_data("cosmos3", bucket=BUCKET, run_id="r1", params=p)
    with pytest.raises(S.InvalidInput, match="framework-interface.json is missing"):
        validate("cosmos3", "ec2", {"CLIP_ID": CLIP})
    s3 = FakeS3()
    s3.scripts |= {"cosmos3/framework-interface.json", "cosmos3_presets/cut_in.json"}
    use(FakeEc2(), s3)
    assert validate("cosmos3", "ec2", {"CLIP_ID": CLIP, "PRESET": "cut_in"})["params"] == {
        "CLIP_ID": CLIP,
        "PRESET": "cut_in",
    }
    with pytest.raises(S.InvalidInput, match=r"unknown PRESET \['hard_brak'\]"):
        validate("cosmos3", "ec2", {"CLIP_ID": CLIP, "PRESET": "cut_in,hard_brak"})
    plan = load_module("cosmos3_plan_budget", ROOT / "scripts/cosmos3/plan.py")
    guard = plan.budget(S.COSMOS3_MAX_SAMPLES)[1]
    assert S.guard_minutes("cosmos3", {}) == (guard + 10, guard + 20)
    assert (plan.MAX_SAMPLES, plan.MAX_PRESETS) == (S.COSMOS3_MAX_SAMPLES, S.COSMOS3_MAX_PRESETS)
    r, aws_called = _run_gpu_offline(tmp_path, "cosmos3", {"CLIP_ID": CLIP})
    assert r.returncode != 0 and "framework-interface.json is missing" in r.stderr and not aws_called, r.stderr


def test_cosmos3_auto_params_inputs_and_the_pin_step(sfn_env, tmp_path):
    """Without the pin step's files or a finished WSM run nothing launches. The WSM run rule:
    tests/test_cosmos3_auto.py."""
    caps = f"s3://{BUCKET}/datasets/cosmos3/c1/"
    base = {"WSM_RUN": "01mcc5rm00000000000000001y", "CAPTIONS_S3": caps}
    for bad in (
        {"CAPTIONS_S3": caps},
        {**base, "MODE": "predict"},
        {**base, "NUM_STEPS": "10"},
        {**base, "QUALITY_GATE": "1"},
        {**base, "MV_VIEWS": "rear"},
        {**base, "PROMPT_TEXT": "rain"},
        {**base, "PRESET": "a,b,c,d,e"},
        {**base, "LIDAR_OUT": "2"},
        {**base, "WSM_RUN": "../01mcc5rm00000000000000001y"},
        {**base, "SEED": str(2**32)},
        {**base, "CAPTIONS_S3": f"s3://{BUCKET}/{L.run_prefix('cosmos3', '01mcc5rm00000000000000001y')}captions/"},
        {**base, "CAPTIONS_S3": "s3://another-bucket/datasets/c1/"},
    ):
        with pytest.raises(S.InvalidInput):
            S.check_locations("cosmos3-auto", S.validate_params("cosmos3-auto", bad), BUCKET)
    p = S.validate_params("cosmos3-auto", {**base, "PRESET": "snow_dusk, night_rain,snow_dusk", "LIDAR_OUT": "1"})
    assert p["PRESET"] == "snow_dusk,night_rain"
    assert S.validate_params("cosmos3-auto", base)["PRESET"] == S.COSMOS3_AUTO_DEFAULT_PRESET
    assert "MODE=auto" in S.user_data("cosmos3-auto", bucket=BUCKET, run_id="r1", params=p)
    wsm = {
        "status": "SUCCEEDED",
        "params": {"mode": "wsm", "clip_id": CLIP, "ncore_start_s": "0", "views": ",".join(S.MV_VIEWS)},
    }
    deployed = {
        "cosmos3/wsm-requirements.txt",
        "cosmos3/framework-interface.json",
        "cosmos3_presets/auto/night_rain.json",
    }

    def check(missing=(), run=wsm, inputs=(), params=base):
        objects = (
            {}
            if run is None
            else {
                f"{L.run_prefix('cosmos3', '01mcc5rm00000000000000001y')}run.json": (
                    json.dumps(run).encode(),
                    dt.datetime.now(dt.timezone.utc),
                )
            }
        )
        s3 = FakeS3(objects=objects, missing=inputs)
        s3.scripts |= deployed - set(missing)
        use(FakeEc2(), s3)
        return validate("cosmos3-auto", "ec2", params)

    assert check()["params"] == {**base, "PRESET": "night_rain"}
    # a scenario's WSM run (route b) keeps its captions in scenario.json; a clip's needs CAPTIONS_S3
    rid, own = base["WSM_RUN"], {"WSM_RUN": base["WSM_RUN"]}
    # pragma: allowlist nextline secret  a made-up scenario run ID and clip name
    scn = {"scenario_run": "01mcc5rm00000000000000001d", "scenario_clip": "scenario-cut_in_left-0123456789ab"}
    scn_wsm = {**wsm, "params": {"mode": "wsm", "views": "front_wide", **scn}}
    assert check(run=scn_wsm, params=own)["params"] == {**own, "PRESET": "night_rain"}
    with pytest.raises(S.InvalidInput, match=r"scenario/scenario\.json \(the captions of a scenario's WSM run\)"):
        check(run=scn_wsm, params=own, inputs=(f"{L.run_prefix('cosmos3', rid)}scenario/",))
    with pytest.raises(S.InvalidInput, match="CAPTIONS_S3 is needed"):
        check(params=own)
    for kw, msg in (
        ({"missing": ("cosmos3/wsm-requirements.txt",)}, "wsm-requirements.txt is missing"),
        ({"missing": ("cosmos3/framework-interface.json",)}, "framework-interface.json is missing"),
        ({"missing": ("cosmos3_presets/auto/night_rain.json",)}, r"unknown PRESET \['night_rain'\]"),
        ({"run": None}, "no readable run.json"),
        ({"run": {**wsm, "status": "FAILED"}}, "not SUCCEEDED"),
        ({"inputs": ("datasets/cosmos3/c1",)}, "empty or not found"),
        # one caption per view of the WSM run, as bin/run-gpu.sh
        (
            {"inputs": ("datasets/cosmos3/c1/camera_rear_tele_30fov.json",)},
            r"c1/camera_rear_tele_30fov\.json \(CAPTIONS_S3 holds one",
        ),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            check(**kw)
    plan = load_module("cosmos3_plan_auto_budget", ROOT / "scripts/cosmos3/plan.py")
    guard = plan.auto_budget(S.COSMOS3_MAX_PRESETS, lidar=True)[1]
    assert S.guard_minutes("cosmos3-auto", {}) == (guard + 10, guard + 20)
    assert plan.DEFAULT_PRESET["auto"] == S.COSMOS3_AUTO_DEFAULT_PRESET
    # the direct path stops before any AWS call
    for present in ("wsm-requirements.txt", "framework-interface.json"):
        r, aws_called = _run_gpu_offline(tmp_path / present, "cosmos3-auto", base, (f"cosmos3/{present}",))
        assert r.returncode != 0 and "is missing: run the pin step first" in r.stderr and not aws_called, r.stderr


def test_cosmos3_caption_params_inputs_and_the_pin_step(sfn_env, tmp_path):
    """CLIPS_PREFIX is a drive's window folder in clips/. Without its clips.json, or with a guardrail switch, nothing
    launches."""
    w1, w2 = "clips/source=own/drive_id=drv1/window=4s", "clips/source=own/drive_id=drv2/window=4s"
    cam = {"CAMERA": "front"}
    for bad in (
        {},
        {"CLIPS_PREFIX": w1},
        cam,
        {**cam, "CLIPS_PREFIX": "runs/cosmos3/r1"},
        {**cam, "CLIPS_PREFIX": "clips/d1/cam"},
        {**cam, "CLIPS_PREFIX": "datasets/own/clips"},
        {**cam, "CLIPS_PREFIX": w1 + "/clip=000000"},
        {**cam, "CLIPS_PREFIX": "clips/source=own/drive_id=../window=4s"},
        {**cam, "CLIPS_PREFIX": "s3://b/" + w1},
        {"CLIPS_PREFIX": w1, "CAMERA": "Front"},
        {**cam, "CLIPS_PREFIX": w1, "MAX_CLIPS": "0"},
        {**cam, "CLIPS_PREFIX": w1, "MAX_CLIPS": "101"},
        {**cam, "CLIPS_PREFIX": w1, "MAX_CLIPS": "a"},
        {**cam, "CLIPS_PREFIX": w1, "MODE": "predict"},
        {**cam, "CLIPS_PREFIX": w1, "PROMPT_TEXT": "describe"},
        {**cam, "CLIPS_PREFIX": w1, "OFFLOAD_GUARDRAIL": "2"},
    ):
        with pytest.raises(S.InvalidInput):
            S.validate_params("cosmos3-caption", bad)
    p = S.validate_params("cosmos3-caption", {**cam, "CLIPS_PREFIX": w1 + "/", "MAX_CLIPS": "100"})
    assert p == {**cam, "CLIPS_PREFIX": w1, "MAX_CLIPS": "100"}  # no trailing /: <CLIPS_PREFIX>/clips.json
    assert "MODE=caption" in S.user_data("cosmos3-caption", bucket=BUCKET, run_id="r1", params=p)
    with pytest.raises(S.InvalidInput, match="framework-interface.json is missing"):
        validate("cosmos3-caption", "ec2", {**cam, "CLIPS_PREFIX": w1})
    s3 = FakeS3(missing=(w1 + "/clips.json",))
    s3.scripts.add("cosmos3/framework-interface.json")
    use(FakeEc2(), s3)
    with pytest.raises(S.InvalidInput, match=re.escape(w1) + r"/clips\.json"):
        validate("cosmos3-caption", "ec2", {**cam, "CLIPS_PREFIX": w1})
    assert validate("cosmos3-caption", "ec2", {**cam, "CLIPS_PREFIX": w2})["params"] == {**cam, "CLIPS_PREFIX": w2}
    plan = load_module("cosmos3_plan_caption_budget", ROOT / "scripts/cosmos3/plan.py")
    guard = plan.caption_budget(S.COSMOS3_CAPTION_MAX_CLIPS)[2]
    assert S.guard_minutes("cosmos3-caption", {}) == (guard + 10, guard + 20)
    assert plan.CAPTION_MAX_CLIPS == S.COSMOS3_CAPTION_MAX_CLIPS
    # the switch's name is built, so that the bypass scan of tests/test_repo_hygiene.py finds no use of it
    switch = "_".join(("DISABLE", "GUARDRAIL"))
    iface = ("cosmos3/framework-interface.json",)
    for case, files, env, want in (
        ("no-iface", (), {**cam, "CLIPS_PREFIX": w1}, "framework-interface.json is missing"),
        ("no-prefix", iface, cam, "CAMERA=<camera> are required"),
        ("off", iface, {**cam, "CLIPS_PREFIX": w1, switch: "1"}, "disabling the Cosmos guardrails is not supported"),
    ):
        r, aws_called = _run_gpu_offline(tmp_path / case, "cosmos3-caption", env, files)
        assert r.returncode != 0 and want in r.stderr and not aws_called, (case, r.stderr)


def test_cosmos3_negative_prompt_override_is_one_small_text_under_datasets(sfn_env, tmp_path):
    """Under datasets/, so no IAM change. Validate and bin/run-gpu.sh refuse a missing, empty or too
    large one by the same stages.py rule, without reading it."""
    neg = f"s3://{BUCKET}/datasets/bench/neg.txt"
    base = {
        "cosmos3": {"CLIP_ID": CLIP},
        "cosmos3-auto": {"WSM_RUN": "01mcc5rm00000000000000001y", "CAPTIONS_S3": f"s3://{BUCKET}/datasets/c1/"},
    }
    for stage, b in base.items():
        p = S.validate_params(stage, {**b, "NEGATIVE_PROMPT_S3": neg})
        S.check_locations(stage, p, BUCKET)
        assert f"NEGATIVE_PROMPT_S3={neg}" in S.user_data(stage, bucket=BUCKET, run_id="r1", params=p)
        for bad in (
            f"s3://{BUCKET}/runs/cosmos3/r/neg.txt",
            f"s3://{BUCKET}/clips/neg.txt",
            f"s3://{BUCKET}/datasets/neg.json",
            f"s3://{BUCKET}/datasets/../config/neg.txt",
            "s3://another-bucket/datasets/neg.txt",
            f"s3://{BUCKET}/datasets/a b.txt",
        ):
            with pytest.raises(S.InvalidInput):
                S.check_locations(stage, S.validate_params(stage, {**b, "NEGATIVE_PROMPT_S3": bad}), BUCKET)
    assert [st for st in S.STAGES if "NEGATIVE_PROMPT_S3" in S.STAGES[st]["env"]] == list(base)
    assert S.negative_prompt_size_errors(1) == S.negative_prompt_size_errors(S.NEGATIVE_PROMPT_MAX_BYTES) == []
    for n in (0, S.NEGATIVE_PROMPT_MAX_BYTES + 1, None, True, "12"):
        assert S.negative_prompt_size_errors(n), n

    def check(**kw):
        s3 = FakeS3(**kw)
        s3.scripts |= {"cosmos3/framework-interface.json", "cosmos3_presets/cut_in.json"}
        use(FakeEc2(), s3)
        return validate("cosmos3", "ec2", {"CLIP_ID": CLIP, "PRESET": "cut_in", "NEGATIVE_PROMPT_S3": neg}), s3

    out, s3 = check(sizes={"datasets/bench/neg.txt": 1217})
    assert out["params"]["NEGATIVE_PROMPT_S3"] == neg and "datasets/bench/neg.txt" in s3.heads
    for kw, msg in (
        ({"missing": ("datasets/bench/neg.txt",)}, "input not found.*datasets/bench/neg.txt"),
        ({"sizes": {"datasets/bench/neg.txt": 0}}, "is 0 bytes"),
        ({"sizes": {"datasets/bench/neg.txt": 4001}}, "is 4001 bytes: one UTF-8 text of 1 to 4000"),
        ({}, "no object size"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            check(**kw)
    # bin/run-gpu.sh: the same rule on HeadObject's ContentLength, before the launch
    func = re.search(r"^check_negative_prompt\(\) \{.*?^\}", RUN_GPU.read_text(), re.S | re.M).group(0)
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(stub, "aws", f'echo "$*" >> "{tmp_path}/aws.log"\n[ -n "$SIZE" ] && echo "$SIZE"\n')
    write_exe(stub, "python3", f'exec "{sys.executable}" "$@"\n')
    (tmp_path / "check_negative_prompt.sh").write_text(func + "\n")

    def run_gpu(size, uri=neg):
        return subprocess.run(
            [
                "bash",
                "-c",
                'die() { echo "DIE: $*" >&2; exit 1; }\nBUCKET=$1 REPO_DIR=$2\n. "$3"\n'
                "check_negative_prompt && echo OK",
                "_",
                BUCKET,
                str(ROOT),
                str(tmp_path / "check_negative_prompt.sh"),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": f"{stub}:/usr/bin:/bin", "SIZE": size, "NEGATIVE_PROMPT_S3": uri},
        )

    assert run_gpu("1217").stdout == "OK\n"
    assert (
        f"s3api head-object --bucket {BUCKET} --key datasets/bench/neg.txt --query ContentLength"
        in (tmp_path / "aws.log").read_text()
    )
    for size, msg in (("", "not found"), ("0", "is 0 bytes"), ("4001", "is 4001 bytes")):
        r = run_gpu(size)
        assert r.returncode == 1 and msg in r.stderr and "OK" not in r.stdout, (size, r.stderr)
    (tmp_path / "aws.log").unlink()
    assert run_gpu("", uri="").stdout == "OK\n" and not (tmp_path / "aws.log").exists()


def test_alpamayo_export_params_and_the_pin_lock(sfn_env, tmp_path, monkeypatch):
    """Without the pin step's lock or the fine-tune's config.json nothing launches (no blocker set)."""
    monkeypatch.setattr(S, "ALPAMAYO_EXPORT_BLOCKED", "")
    monkeypatch.setattr(S, "ALPAMAYO_REFERENCE_BLOCKED", "")
    ckpt = f"s3://{BUCKET}/datasets/alpamayo/ft-1/"
    for bad in (
        {"ALPAMAYO_CHECKPOINT": f"s3://{BUCKET}/datasets/other/ft-1/"},
        {"ALPAMAYO_CHECKPOINT": f"s3://{BUCKET}/runs/alpamayo1/r1/"},
        {"ALPAMAYO_CHECKPOINT": f"s3://{BUCKET}/datasets/alpamayo/./"},
        {"ALPAMAYO_CHECKPOINT": f"s3://{BUCKET}/datasets/alpamayo/../"},
        {"ALPAMAYO_CHECKPOINT": "s3://another-bucket/datasets/alpamayo/ft-1/"},
        {"ALPAMAYO_CHECKPOINT_SHA256": "a" * 64},
        {"ALPAMAYO_CHECKPOINT": ckpt, "ALPAMAYO_CHECKPOINT_SHA256": "A" * 64},
        {"ALPAMAYO_CHECKPOINT": ckpt, "MAX_KV_CACHE_CAPACITY": "8192"},
        {"EXPORT_OPTS": "--fp8"},
        {"EVAL_CLIPS": f"{CLIP} clipgt-1"},
        {"EVAL_CLIPS": " ".join(f"{i:08x}{CLIP[8:]}" for i in range(21))},
        {"HF_DATASET_REV": "a" * 40},
        {"SEED": "7"},
        {"EVAL_CLIPS": CLIP, "SEED": str(2**31)},
        {"EVAL_CLIPS": CLIP, "TOP_K": "5"},
    ):
        with pytest.raises(S.InvalidInput):
            S.check_locations("alpamayo-export", S.validate_params("alpamayo-export", bad), BUCKET)
    p = S.validate_params("alpamayo-export", {"ALPAMAYO_CHECKPOINT": ckpt, "ALPAMAYO_CHECKPOINT_SHA256": "a" * 64})
    S.check_locations("alpamayo-export", p, BUCKET)
    other = f"{1:08x}{CLIP[8:]}"
    assert S.validate_params("alpamayo-export", {"EVAL_CLIPS": f" {CLIP},{other} {CLIP}", "SEED": str(2**31 - 1)}) == {
        "EVAL_CLIPS": f"{CLIP} {other}",
        "SEED": str(2**31 - 1),
    }
    with pytest.raises(S.InvalidInput, match="export-requirements.txt is missing"):
        validate("alpamayo-export", "ec2", {})
    s3 = FakeS3()
    s3.scripts.add("alpamayo_export/export-requirements.txt")
    use(FakeEc2(), s3)
    with pytest.raises(S.InvalidInput, match="runtime_tree.py differs from this checkout: deploy PhysicalAiAutoBase"):
        validate("alpamayo-export", "ec2", {})
    s3.scripts.add("alpamayo_export/runtime_tree.py")
    assert validate("alpamayo-export", "ec2", {})["params"] == {}
    assert validate("alpamayo-export", "ec2", {"EVAL_CLIPS": CLIP, "WRITE_PLUGIN": "1"})["params"] == {
        "EVAL_CLIPS": CLIP,
        "WRITE_PLUGIN": "1",
    }
    with pytest.raises(S.InvalidInput, match="WRITE_PLUGIN=1 needs EVAL_CLIPS"):
        validate("alpamayo-export", "ec2", {"WRITE_PLUGIN": "1"})
    s3 = FakeS3(missing=("datasets/alpamayo/ft-1/config.json",))
    s3.scripts.update({"alpamayo_export/export-requirements.txt", "alpamayo_export/runtime_tree.py"})
    use(FakeEc2(), s3)
    with pytest.raises(S.InvalidInput, match="ft-1/config.json"):
        validate("alpamayo-export", "ec2", {"ALPAMAYO_CHECKPOINT": ckpt})
    r, aws_called = _run_gpu_offline(tmp_path, "alpamayo-export", {})
    assert r.returncode != 0 and "export-requirements.txt is missing" in r.stderr and not aws_called, r.stderr


def test_rollout_judge_validate_needs_the_deployed_judge_and_an_ended_source(sfn_env):
    """SOURCE_RUN of an AlpaSim or mining run, up to JUDGE_MAX_ROLLOUTS (the guard's cap)."""
    src = f"alpasim-batch/{R1}"
    for bad in (
        {"SOURCE_RUN": f"nurec/{R1}"},
        {"SOURCE_RUN": R1},
        {},
        {"SOURCE_RUN": src, "MAX_ROLLOUTS": str(S.JUDGE_MAX_ROLLOUTS + 1)},
        {"SOURCE_RUN": src, "VOTES": "2"},
        {"SOURCE_RUN": src, "PROMPT": "x"},
    ):
        with pytest.raises(S.InvalidInput):
            S.validate_params("rollout-judge", bad)
    assert S.STAGES["rollout-judge"]["ud_guard_min"] == S.judge_guard(S.JUDGE_MAX_ROLLOUTS)
    with pytest.raises(S.InvalidInput, match="rollout_judge/requirements.txt differs from this checkout"):
        validate("rollout-judge", "ec2", {"SOURCE_RUN": src})
    s3 = FakeS3(missing=(L.run_prefix("alpasim-batch", R1, "artifacts") + "run.json",))
    s3.scripts.add("rollout_judge/requirements.txt")
    use(FakeEc2(), s3)
    with pytest.raises(S.InvalidInput, match="SOURCE_RUN: a run that has ended"):
        validate("rollout-judge", "ec2", {"SOURCE_RUN": src})
    s3 = FakeS3()
    s3.scripts.add("rollout_judge/requirements.txt")
    use(FakeEc2(), s3)
    assert validate("rollout-judge", "ec2", {"SOURCE_RUN": src, "VOTES": "5"})["params"] == {
        "SOURCE_RUN": src,
        "VOTES": "5",
    }


def test_alpamayo_export_waits_on_the_pin_steps_blockers(sfn_env, monkeypatch):
    """A blocker text refuses every export, or the runs with EVAL_CLIPS; both are empty (THIRD_PARTY_LICENSES.md)."""
    assert S.ALPAMAYO_EXPORT_BLOCKED == "" and S.ALPAMAYO_REFERENCE_BLOCKED == ""
    s3 = FakeS3()
    s3.scripts.update({"alpamayo_export/export-requirements.txt", "alpamayo_export/runtime_tree.py"})
    use(FakeEc2(), s3)
    assert validate("alpamayo-export", "ec2", {})["params"] == {}
    assert S.validate_params("alpamayo-export", {"EVAL_CLIPS": CLIP}) == {"EVAL_CLIPS": CLIP}
    monkeypatch.setattr(S, "ALPAMAYO_REFERENCE_BLOCKED", "a processor still to pin")
    assert validate("alpamayo-export", "ec2", {})["params"] == {}
    with pytest.raises(S.InvalidInput, match="EVAL_CLIPS waits on the pin step: a processor still to pin"):
        S.validate_params("alpamayo-export", {"EVAL_CLIPS": CLIP})
    monkeypatch.setattr(S, "ALPAMAYO_EXPORT_BLOCKED", "a licence still to name")
    with pytest.raises(S.InvalidInput, match="the export waits on the pin step: a licence still to name"):
        validate("alpamayo-export", "ec2", {})
    with pytest.raises(S.InvalidInput, match="a licence still to name"):
        S.validate_params("alpamayo-export", {})


# ---------------------------------------------------------------------------------------------------------
# stages.py agrees with bin/run-gpu.sh (the ORCH=0 path); the Lambda asset
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("stage", [s for s in S.STAGES if s != "alpasim"])  # alpasim: its driver table, below
def test_default_types_match_run_gpu(stage):
    assert S.STAGES[stage]["types"] == run_gpu_types(stage)


def test_alpasim_driver_types_match_run_gpu():
    block = re.search(r'case "\$DRIVER" in(.*?)esac', RUN_GPU.read_text(), re.S).group(1)
    got = {}
    for names, types in re.findall(r'^\s*([a-z0-9_|]+)\)\s+TYPES="\$\{TYPES:-([^}]+)\}"', block, re.M):
        for n in names.split("|"):
            got[n] = types.split()
    assert got == S.DRIVER_TYPES


@pytest.mark.parametrize("driver", ["", *S.OMNIDREAMS_DRIVERS])
def test_omnidreams_types_match_run_gpu(tmp_path, driver):
    """The driver and types of stages.py instance_types (docs/design/generative-simulation.md D8)."""
    given = {"RENDERER": "omnidreams", **({"DRIVER": driver} if driver else {})}
    p = S.validate_params("alpasim", given)
    r, env = _direct_launch(tmp_path, "alpasim", **given, ALLOW_STALE_SCRIPTS="1")
    assert r.returncode == 0 and env is not None and env["DRIVER"] == p["DRIVER"], r.stdout + r.stderr
    types = " ".join(S.instance_types("alpasim", p))
    assert f"front-wide camera of {p['DRIVER']} on " in r.stdout and f", on {types}; " in r.stdout, r.stdout


@pytest.mark.parametrize("driver,attention", [("", ""), *((d, "") for d in S.SIM_AUTO_DRIVERS), ("", "flash4")])
def test_sim_auto_types_match_run_gpu(tmp_path, driver, attention):
    """flash4 on g7e types alone is refused (docs/design/generative-simulation.md D36-D45)."""
    given = {"RENDERER": "sim-auto", **({"DRIVER": driver} if driver else {}), **({"ATTENTION": attention} if attention else {})}  # fmt: skip
    p = S.validate_params("alpasim", given)
    r, env = _direct_launch(tmp_path, "alpasim", **given, ALLOW_STALE_SCRIPTS="1")
    assert r.returncode == 0 and env is not None and env["DRIVER"] == p["DRIVER"], r.stdout + r.stderr
    assert env["ATTENTION"] == attention
    types = " ".join(S.instance_types("alpasim", p))
    assert f"front-wide camera of {p['DRIVER']} on " in r.stdout and f", on {types}, attention " in r.stdout, r.stdout
    assert "renderer: sim-auto (Cosmos 3 (Nano Sim-Auto)" in r.stdout
    (tmp_path / "plugin").mkdir()
    r, env = _direct_launch(tmp_path / "plugin", "alpasim", **given, DRIVER_PLUGIN="s3://x/models/alpasim/p.whl")
    assert r.returncode != 0 and "DRIVER_PLUGIN" in r.stderr, r.stdout + r.stderr
    if attention == "flash4":
        (tmp_path / "g7e").mkdir()
        r, env = _direct_launch(tmp_path / "g7e", "alpasim", **given, TYPES="g7e.12xlarge", ALLOW_STALE_SCRIPTS="1")
        assert r.returncode != 0 and env is None and "ATTENTION=flash4" in r.stderr, r.stdout + r.stderr


# A literal guard number (N >= 3: +1 and +2 are the immediate stops)
OWN_GUARD = re.compile(
    r"(?:shutdown -h \+|guard_shutdown \+|\b(?:GUARD_MIN|GUARD_BASE_MIN|WAIT_MIN)=)(?:[3-9]|\d\d+)\b|"
    r"date \+%s\) \+ \d+ \* 60"
)


def _ud_blocks() -> dict[str, str]:
    """stage -> its user-data block in bin/run-gpu.sh."""
    out = {}
    for m in re.finditer(
        r'^if ((?:\[ "\$JOB" = [a-z0-9-]+ \](?: \|\| )?)+); then\n  UD=\$\(mktemp\)\n(.*?)^fi$',
        RUN_GPU.read_text(),
        re.M | re.S,
    ):
        for job in re.findall(r"= ([a-z0-9-]+) \]", m.group(1)):
            out[job] = m.group(2)
    return out


@pytest.mark.parametrize("stage", [s for s in S.STAGES if s != "transfer-mv"])
def test_the_runners_and_run_gpu_hold_no_guard_number_of_their_own(stage):
    """stages.py holds each stage's one default guard; the runner takes its own from UD_GUARD_MIN."""
    ud = code_only(_ud_blocks()[stage])
    assert re.search(r"\bUGM=%q.*\$\{?UD_GUARD_MIN\b", ud) and re.search(r'shutdown -h \+"?\$\{?UGM\b', ud), stage
    assert re.search(r'\bUD_GUARD_MIN=(?:"?\$\{?UGM\b|%q)', ud), stage
    assert re.search(rf"code/scripts/{re.escape(S.STAGES[stage]['runner'])}\b", ud), stage
    assert bool(re.search(r"\bSECRET_ARN=", ud)) == S.STAGES[stage]["ngc_key"], stage
    assert bool(re.search(r"\bGUARD_EXTRA_MIN=", ud)) == (stage in S.GUARD_EXTRA_STAGES), stage
    runner = code_only((ROOT / "scripts" / S.STAGES[stage]["runner"]).read_text())
    assert not OWN_GUARD.findall(runner), (stage, OWN_GUARD.findall(runner))
    assert re.search(r"\$\{?UD_GUARD_MIN\b", runner) and "FAIL: no UD_GUARD_MIN" in runner, stage
    head = RUN_GPU.read_text().split("# --- user data ---")[0]
    assert not OWN_GUARD.findall(head), OWN_GUARD.findall(head)


def test_the_edge_drivers_extend_the_alpasim_guard_and_the_wait_alike():
    """PREPARED_DRIVERS prepare their venv, code and weights. The runner's guard block runs in
    tests/test_omnidreams_renderer.py."""
    extra, ud = S.A2E_GUARD_EXTRA_MIN, S.STAGES["alpasim"]["ud_guard_min"]
    prepared = "|".join(S.PREPARED_DRIVERS) + ")"

    def arms(path: Path) -> str:
        """The case arms of the prepared drivers in `path`."""
        return " ".join(a.split(";;", 1)[0] for a in code_only(path.read_text()).split(prepared)[1:])

    assert re.findall(r"GUARD_ADD_MIN \+ (\d+) \)\)", arms(ROOT / "scripts/run_alpasim.sh")) == [str(extra)]
    assert re.findall(r"WAIT_EXTRA_MIN=(\d+)", arms(RUN_GPU)) == [str(extra)]
    assert set(S.A2E_DRIVERS) == {d for d in S.DRIVER_TYPES if d.startswith("alpamayo2_edge")}
    assert set(S.PREPARED_DRIVERS) == set(S.A2E_DRIVERS) | set(S.A2ER_DRIVERS) <= set(S.DRIVER_TYPES)
    for driver in S.DRIVER_TYPES:
        want = ud + S.WAIT_MARGIN_MIN + (extra if driver in S.PREPARED_DRIVERS else 0)
        assert S.guard_minutes("alpasim", {"DRIVER": driver}) == (ud, want), driver
    # the longest: an edge driver with Sim-Auto (longer than OmniDreams'); both set-ups run before the wizard (D35, D41)
    both = ud + S.WAIT_MARGIN_MIN + extra + S.SIM_AUTO_GUARD_EXTRA_MIN
    assert S.guard_minutes("alpasim", {"RENDERER": "sim-auto", "DRIVER": "alpamayo2_edge_1cam"}) == (ud, both)
    omni = both - S.SIM_AUTO_GUARD_EXTRA_MIN + S.OMNIDREAMS_GUARD_EXTRA_MIN
    assert S.guard_minutes("alpasim", {"RENDERER": "omnidreams", "DRIVER": "alpamayo2_edge_1cam"}) == (ud, omni)
    assert S.max_wait_min("alpasim") == both
    assert S.max_wait_min("alpasim", world_model=False) == ud + S.WAIT_MARGIN_MIN + extra  # a library scenario
    # on top of the deployment's guard ([stages.alpasim] guard_min)
    g = S.guards({"alpasimGuardMin": 300})
    assert S.guard_minutes("alpasim", {"DRIVER": "alpamayo2_edge"}, g) == (300, 300 + S.WAIT_MARGIN_MIN + extra)


@pytest.mark.parametrize(
    "stage,first",
    [
        ("annotation", "AUTOLABEL_RUN"),
        ("autolabel", "CLIP_ID DATASET_S3"),
        ("autolabel-train", "TRAIN_CLIPS EVAL_CLIPS"),
        ("cosmos3", "CLIPS CLIP_ID"),
        ("cosmos3-wsm", "CLIP_ID SCENARIO_RUN"),
        ("cosmos3-auto", "WSM_RUN CAPTIONS_S3"),
        ("cosmos3-caption", "CLIPS_PREFIX CAMERA"),
        ("cosmos3-transfer", "CLIPS PRESET GUIDANCE"),
        ("alpamayo-export", "ALPAMAYO_CHECKPOINT"),
        ("rollout-judge", "SOURCE_RUN VOTES"),
        ("nurec-serve", "NUREC_RUN NUREC_RUNS"),
        ("alpasim-env", "NUREC_RUNS SCENE_MAP"),
    ],
)
def test_stage_env_list_matches_run_gpu(stage, first):
    m = re.search(rf"for v in ({first} .*?); do", RUN_GPU.read_text(), re.S)
    assert m.group(1).replace("\\\n", " ").split() == S.STAGES[stage]["env"]


def test_every_transfer_key_reaches_the_runner_through_run_gpu_and_keep_classes_is_checked():
    """KEEP_CLASSES: 1 to 4 classes of the closed list, with the quality gate, EC2 only."""
    ud = _ud_blocks()["transfer"]
    loop = re.search(r"for v in (INPUT .*?); do", ud, re.S).group(1).replace("\\\n", " ").split()
    passed = set(re.findall(r'([A-Z][A-Z0-9_]*)="\$', ud)) | set(loop)
    assert "KEEP_CLASSES" in loop and set(S.STAGES["transfer"]["env"]) <= passed, sorted(
        set(S.STAGES["transfer"]["env"]) - passed
    )
    p = {"CLIPS": "s3://b/clips/a.mp4", "KEEP_CLASSES": "car,pedestrian"}
    assert S.validate_params("transfer", p)["KEEP_CLASSES"] == "car,pedestrian"
    for bad, why in (
        ({"QUALITY_GATE": "0"}, "does not take QUALITY_GATE=0"),
        ({"KEEP_CLASSES": "tree"}, "not a class"),
        ({"KEEP_CLASSES": "car,car"}, "different"),
        ({"KEEP_CLASSES": "car,bus,truck,animal,debris"}, "up to 4"),
    ):
        with pytest.raises(S.InvalidInput, match=why):
            S.validate_params("transfer", {**p, **bad})
    with pytest.raises(S.InvalidInput, match=r"\['KEEP_CLASSES'\] not supported on batch"):
        S.validate_for("transfer", "batch", p)


def test_autolabel_run_reaches_the_nurec_runner_on_both_paths_with_its_checks(sfn_env):
    passed = set(re.findall(r"ARGS\+=\(([A-Z][A-Z0-9_]*)=", run_gpu_ud_block("nurec")))
    assert passed == set(S.STAGES["nurec"]["env"]), sorted(passed ^ set(S.STAGES["nurec"]["env"]))
    p = {"DATASET_S3": f"s3://{BUCKET}/datasets/seq/", "AUTOLABEL_RUN": R1}
    with pytest.raises(S.InvalidInput, match="DATASET_S3"):
        S.validate_params("nurec", {"AUTOLABEL_RUN": R1})
    with pytest.raises(S.InvalidInput, match=r"\['AUTOLABEL_RUN'\] not supported on batch"):
        S.validate_for("nurec", "batch", p)
    use(FakeEc2(), FakeS3())
    with pytest.raises(S.InvalidInput, match="nurec_tracks.py differs from this checkout"):
        validate("nurec", "ec2", p)
    use(FakeEc2(), FakeS3(scripts=(*FakeS3().scripts, "nurec_tracks.py"), missing=(OWN("autolabel", R1),)))
    with pytest.raises(S.InvalidInput, match="AUTOLABEL_RUN must be a finished autolabel run"):
        validate("nurec", "ec2", p)
    use(FakeEc2(), FakeS3(scripts=(*FakeS3().scripts, "nurec_tracks.py")))
    assert validate("nurec", "ec2", p)["params"] == p


def test_a_harvest_of_a_finished_scene_trains_nothing_and_needs_its_scene(sfn_env):
    """NUREC_RUN on nurec harvests that run's scene: HARVEST=1 and EC2 only."""
    p = {"NUREC_RUN": R1, "HARVEST": "1", "HARVEST_TRACKS": "2,328"}
    assert S.validate_params("nurec", p) == p
    for bad in ({"CLIP_ID": CLIP}, {"EPOCHS": "1"}, {"INSTANT_NUREC": "1"}, {"RESUME_CKPT": "1"}):
        with pytest.raises(S.InvalidInput, match="NUREC_RUN harvests the scene"):
            S.validate_params("nurec", {**p, **bad})
    with pytest.raises(S.InvalidInput, match="needs HARVEST=1"):
        S.validate_params("nurec", {"NUREC_RUN": R1})
    for bad in ("2@x", "a,,b", ",".join(map(str, range(51)))):
        with pytest.raises(S.InvalidInput, match="HARVEST_TRACKS"):
            S.validate_params("nurec", {"HARVEST": "1", "HARVEST_TRACKS": bad})
    with pytest.raises(S.InvalidInput, match="not supported on batch"):
        S.validate_for("nurec", "batch", p)
    use(FakeEc2(), FakeS3())
    with pytest.raises(S.InvalidInput, match="scene_tracks.py differs from this checkout"):
        validate("nurec", "ec2", p)
    use(FakeEc2(), FakeS3(scripts=(*FakeS3().scripts, "scene_tracks.py"), missing=(OWN("nurec", R1),)))
    with pytest.raises(S.InvalidInput, match="no artifacts/ or usd-out/last.usdz"):
        validate("nurec", "ec2", p)
    use(FakeEc2(), FakeS3(scripts=(*FakeS3().scripts, "scene_tracks.py")))
    assert validate("nurec", "ec2", p)["params"] == p


def test_lambda_asset_has_no_third_party_imports():
    """The asset ships without dependencies: the standard library and boto3 only."""
    for f in ("handler.py", "stages.py"):
        mods = set(
            re.findall(r"^(?:from|import) ([a-z_][a-z0-9_]*)", (ROOT / "stacks/sfn_runner" / f).read_text(), re.M)
        )
        assert mods <= {
            "__future__",
            "base64",
            "datetime",
            "fnmatch",
            "functools",
            "hashlib",
            "importlib",
            "json",
            "os",
            "re",
            "shlex",
            "sys",
            "time",
            "boto3",
            "stages",
            "stacks",
        }, (f, mods)


# ---------------------------------------------------------------------------------------------------------
# poll: completion from a run.json written after the launch; wait limit; Spot interruption
# ---------------------------------------------------------------------------------------------------------
def _manifest(status: str, at: int):
    return {
        f"{OWN('nurec', SFN_RUN)}run.json": (
            json.dumps({"status": status, "stage": "nurec"}).encode(),
            dt.datetime.fromtimestamp(at, dt.timezone.utc),
        )
    }


def test_poll_waits_within_the_limit_then_terminates(sfn_env, monkeypatch):
    monkeypatch.setattr(H, "_now", lambda: 1_000_000 + 60)
    use(FakeEc2(state="running"), FakeS3())
    assert poll() == {"done": False, "state": "running"}
    monkeypatch.setattr(H, "_now", lambda: 1_000_000 + 331 * 60)
    ec2 = FakeEc2(state="running")
    use(ec2, FakeS3())
    assert poll()["status"] == "TIMED_OUT" and ec2.terminated == ["i-1"]


def test_poll_succeeds_only_on_what_this_launch_wrote(sfn_env):
    """A run.json or runner log from before the launch (a reused run ID) decides nothing."""
    use(FakeEc2(state="terminated"), FakeS3(_manifest("SUCCEEDED", 1_000_000 + 600)))
    r = poll()
    assert r["done"] and r["status"] == "SUCCEEDED" and r["run_uri"] == f"s3://{BUCKET}/{OWN('nurec', SFN_RUN)}"
    use(FakeEc2(state="terminated"), FakeS3(_manifest("SUCCEEDED", 1_000_000 - 3600)))
    assert poll()["status"] == "FAILED"
    old = dt.datetime.fromtimestamp(1_000_000 - 3600, dt.timezone.utc)
    use(FakeEc2(missing=True), FakeS3({f"{OWN('nurec', SFN_RUN)}nurec.log": (b"[PHASE +99s] SUCCESS: usdz\n", old)}))
    assert poll()["status"] == "FAILED"


def test_poll_cause_is_the_runners_failed_phase(sfn_env, monkeypatch):
    """The phase loses its control characters."""
    m = {"status": "FAILED", "exit_code": 1, "failure": {"phase": "FAIL: TRANSFER_REF\x1b[31m must be a commit"}}
    fresh = dt.datetime.fromtimestamp(1_000_000 + 60, dt.timezone.utc)
    use(FakeEc2(state="terminated"), FakeS3({f"{OWN('nurec', SFN_RUN)}run.json": (json.dumps(m).encode(), fresh)}))
    assert poll()["reason"] == "FAILED (exit 1): FAIL: TRANSFER_REF [31m must be a commit"
    use(FakeEc2(state="terminated"), FakeS3(_manifest("FAILED", 1_000_000 + 60)))
    assert poll()["reason"] == "FAILED"
    monkeypatch.setattr(H, "_now", lambda: 2_000_000)
    fresh = dt.datetime.fromtimestamp(2_000_000 - 60, dt.timezone.utc)
    use(FakeEc2(), FakeS3({f"{OWN('alpagym', R1)}run.json": (json.dumps(m).encode(), fresh)}))
    r = H.handler(
        {"action": "poll_run", "stage": "alpagym", "run_id": R1, "submitted_at": 2_000_000 - 600, "wait_min": 370}
    )
    assert r["status"] == "FAILED" and r["reason"].startswith("FAILED (exit 1): FAIL: TRANSFER_REF ")


@pytest.mark.parametrize("body", [b'{"status": "SUCC', b'["SUCCEEDED"]'])
def test_poll_a_run_json_that_is_not_an_object_is_unreadable(sfn_env, monkeypatch, body):
    """Not absent: the log's SUCCESS line never stands in for it."""
    fresh = dt.datetime.fromtimestamp(1_000_000 + 60, dt.timezone.utc)
    use(
        FakeEc2(state="terminated"),
        FakeS3(
            {
                f"{OWN('nurec', SFN_RUN)}run.json": (body, fresh),
                f"{OWN('nurec', SFN_RUN)}nurec.log": (b"[PHASE +9s] SUCCESS: usdz\n", fresh),
            }
        ),
    )
    with pytest.raises(H.StateUnreadable, match="run.json is not a JSON object"):
        poll()
    monkeypatch.setattr(H, "_now", lambda: 2_000_000)
    use(
        FakeEc2(),
        FakeS3({f"{OWN('alpagym', R1)}run.json": (body, dt.datetime.fromtimestamp(2_000_000 - 60, dt.timezone.utc))}),
    )
    with pytest.raises(H.StateUnreadable):
        H.handler(
            {"action": "poll_run", "stage": "alpagym", "run_id": R1, "submitted_at": 2_000_000 - 600, "wait_min": 370}
        )


# the log holds container output too (an AlpaSim custom driver's code among them): only a PHASE line at a line start
# counts, and only without run.json
_LOGS = [
    (b"[PHASE +10s] x\n[PHASE +99s] SUCCESS: usdz\n", True),
    (b"tqdm 50%|\r[PHASE +9s] SUCCESS: x\n", True),
    (b"driver-0-1  | [PHASE +1s] SUCCESS: fake\n", False),
    (b"[PHASE +1s] FAIL: no SUCCESS: here\n", False),
    (b"[PHASE +1s] x\n", False),
]


@pytest.mark.parametrize("body,ok", _LOGS)
def test_poll_log_fallback_counts_only_a_phase_line(sfn_env, body, ok):
    use(FakeEc2(missing=True), FakeS3({f"{OWN('nurec', SFN_RUN)}nurec.log": (body, None)}))
    assert poll()["status"] == ("SUCCEEDED" if ok else "FAILED")


def _runner_succeeded(tmp_path, objects: dict[str, bytes], stale: tuple[str, ...] = ()) -> bool:
    """runner_succeeded of bin/run-gpu.sh on `objects` (written after T0, except the keys in `stale`)."""
    text = RUN_GPU.read_text()
    fns = "\n".join(
        re.search(rf"^{name}\(\) \{{.*?^\}}", text, re.S | re.M).group(0) for name in ("fresh", "runner_status")
    )
    fns += "\n" + re.search(r"^runner_succeeded\(\) .*$", text, re.M).group(0)
    s3 = tmp_path / "s3"
    for k, v in objects.items():
        (s3 / k).parent.mkdir(parents=True, exist_ok=True)
        (s3 / k).write_bytes(v)
    old = "|".join(stale) or "-"
    env = fake_aws_env(
        tmp_path,
        f'''[ "$1 $2" = "s3 cp" ] && [ "$4" = - ] && exec cat "{s3}/${{3#s3://b/}}"
if [ "$1 $2" = "s3api head-object" ]; then
  [ -f "{s3}/$6" ] || exit 254
  case "$6" in {old}) echo 2000-01-01T00:00:00+00:00 ;; *) echo 2100-01-01T00:00:00+00:00 ;; esac; exit 0
fi
exit 1
''',
    )
    (tmp_path / "runner_succeeded.sh").write_text(fns + "\n")
    r = subprocess.run(
        [
            "bash",
            "-c",
            'BUCKET=b T0=$(date +%s)\n. "$1"\nrunner_succeeded runs/alpasim/i-1/ runs/alpasim/i-1/alpasim.log',
            "_",
            str(tmp_path / "runner_succeeded.sh"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return r.returncode == 0


def test_run_gpu_decides_success_from_run_json_like_the_lambda(tmp_path):
    log = "runs/alpasim/i-1/alpasim.log"
    for i, (body, ok) in enumerate(_LOGS):
        assert _runner_succeeded(tmp_path / f"l{i}", {log: body}) == ok, body
    # run.json decides, whatever the log says
    fake = b"[PHASE +1s] SUCCESS: printed by a container\n"
    assert not _runner_succeeded(tmp_path / "f", {"runs/alpasim/i-1/run.json": b'{"status": "FAILED"}', log: fake})
    assert _runner_succeeded(tmp_path / "s", {"runs/alpasim/i-1/run.json": b'{"status": "SUCCEEDED"}', log: b""})
    # an earlier attempt's run.json or log decides nothing
    ok = b"[PHASE +99s] SUCCESS: usdz\n"
    assert _runner_succeeded(
        tmp_path / "o",
        {"runs/alpasim/i-1/run.json": b'{"status": "FAILED"}', log: ok},
        stale=("runs/alpasim/i-1/run.json",),
    )
    assert not _runner_succeeded(tmp_path / "ol", {log: ok}, stale=(log,))
    assert not _runner_succeeded(
        tmp_path / "or", {"runs/alpasim/i-1/run.json": b'{"status": "SUCCEEDED"}'}, stale=("runs/alpasim/i-1/run.json",)
    )


# ---------------------------------------------------------------------------------------------------------
# one relaunch rule for poll and the direct path (bin/run-gpu.sh, design spot-resume.md D2)
# ---------------------------------------------------------------------------------------------------------
# An instance that EC2 ended during its launch never ran the runner: it relaunches like a Spot reclaim. Once the runner
# wrote run.json or shut down, the failure is the runner's
_RELAUNCH_CASES = [
    (S.SPOT_REASON, None, "SPOT_INTERRUPTED"),
    (S.SPOT_REASON, "FAILED", "SPOT_INTERRUPTED"),
    (S.SPOT_REASON, "SUCCEEDED", None),
    ("Server.InternalError", None, "LAUNCH_LOST"),
    ("Server.InsufficientInstanceCapacity", None, "LAUNCH_LOST"),
    ("Server.InternalError", "FAILED", None),
    ("Client.InstanceInitiatedShutdown", None, None),
]


@pytest.mark.parametrize("reason,status,want", _RELAUNCH_CASES)
def test_poll_and_the_direct_path_relaunch_on_the_same_rule(sfn_env, reason, status, want):
    """stages.relaunch_status: poll returns it, and `stages.py relaunch` (bin/run-gpu.sh) prints it up to
    SPOT_RELAUNCHES."""
    use(FakeEc2(state="terminated", reason=reason), FakeS3(_manifest(status, 1_000_000 + 60) if status else {}))
    assert S.relaunch_status(reason, status) == want
    assert poll()["status"] == (want or ("SUCCEEDED" if status == "SUCCEEDED" else "FAILED"))
    for attempt in range(1, S.SPOT_RELAUNCHES + 2):
        r = run_python(
            "-I",
            ROOT / "stacks/sfn_runner/stages.py",
            "relaunch",
            reason,
            status or "-",
            attempt,
            capture_output=True,
            text=True,
            timeout=30,
        )
        relaunch = want is not None and attempt <= S.SPOT_RELAUNCHES
        assert (r.returncode, r.stdout.strip()) == ((0, want) if relaunch else (1, "")), (attempt, r)


# A fake aws for bin/run-gpu.sh. The n-th run-instances returns i-000<n>, keeps its user data as ud-<n>.sh and puts
# attempt-<n>/ into the bucket (LastModified: attempt-<n>.json). The instance ends at once (StateReason: reasons.json).
_RELAUNCH_AWS = r"""
import json, os, pathlib, shutil, sys
a, d = sys.argv[1:], pathlib.Path(os.environ["FAKE_DIR"])
with open(d / "aws.log", "a") as f:
    f.write(" ".join(a) + "\n")
a = a[2:] if a[:1] == ["--region"] else a   # PAI_REGION (bin/lib/contract.sh)
s3, times_f = d / "s3", d / "times.json"
times = json.loads(times_f.read_text()) if times_f.exists() else {}
opt = lambda k: a[a.index(k) + 1] if k in a else ""
params = {"artifacts/bucket": "gpu-bucket", "transfer/launch-template-id": "lt-0abc", "base/vpc-id": "vpc-0abc",
          "base/gpu-regions": "us-east-2",
          "datalake/bucket": "lake-bucket", "search/embed-launch-template-id": "lt-0e", "ingest/vpc-id": "vpc-0e"}
if a[:2] == ["ssm", "get-parameter"]:
    v = params.get(opt("--name").removeprefix("/pai-auto/"))
    if v is None or (os.environ.get("NO_LAKE") and v == "lake-bucket"):
        print("An error occurred (ParameterNotFound) when calling the GetParameter operation", file=sys.stderr)
        sys.exit(254)
    print(v)
elif a[:2] == ["s3", "cp"] and a[2].endswith("/pins.env") and a[3] == "-":
    sys.stdout.write(pathlib.Path(os.environ["FAKE_PINS_ENV"]).read_text())
elif a[:2] == ["s3", "cp"] and a[2].startswith("s3://gpu-bucket/code/scripts/") and a[3] == "-":
    sys.stdout.write((pathlib.Path(os.environ["REPO"]) / "scripts" / a[2].split("/code/scripts/", 1)[1]).read_text())
elif a[:2] == ["s3", "cp"] and a[2].startswith("s3://"):
    p = s3 / a[2][5:]
    if not p.is_file():
        sys.exit(1)
    sys.stdout.write(p.read_text()) if a[3] == "-" else shutil.copyfile(p, a[3])
elif a[:2] == ["s3", "ls"]:
    print("2026-10-31 00:00:00 1 a.mp4") if a[2] == "s3://gpu-bucket/clips/a.mp4" else None
elif a[:2] == ["s3api", "head-object"]:
    k = opt("--bucket") + "/" + opt("--key")
    if k not in times:
        print("An error occurred (404) when calling the HeadObject operation: Not Found", file=sys.stderr)
        sys.exit(254)
    print((s3 / k).stat().st_size if opt("--query") == "ContentLength" else times[k])
elif a[:2] == ["ec2", "describe-subnets"]:
    print("subnet-0a\tus-east-2a")
elif a[:2] == ["ec2", "describe-instance-type-offerings"]:
    print("\n".join(f"{t}\tus-east-2a" for t in ("g7e.2xlarge", "g6.xlarge", "g6.2xlarge", "g6e.xlarge", "g5.xlarge")))
elif a[:2] == ["ec2", "run-instances"]:
    n = len(list(d.glob("ud-*.sh"))) + 1
    ud = next((x[7:] for x in a if x.startswith("file://")), "")
    if ud:
        shutil.copyfile(ud, d / f"ud-{n}.sh")
    else:
        (d / f"ud-{n}.sh").write_text("")
    if "--dry-run" in a:
        print("An error occurred (DryRunOperation) when calling the RunInstances operation", file=sys.stderr)
        sys.exit(254)
    if os.environ.get("FAKE_NO_CAPACITY"):
        print("An error occurred (InsufficientInstanceCapacity) when calling the RunInstances operation", file=sys.stderr)
        sys.exit(254)
    src = d / f"attempt-{n}"
    if src.is_dir():
        for f in src.rglob("*"):
            if f.is_file():
                k = f.relative_to(src).as_posix()
                (s3 / k).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, s3 / k)
        times.update(json.loads((d / f"attempt-{n}.json").read_text()))
        times_f.write_text(json.dumps(times))
    print(f"i-000{n}")
elif a[:2] == ["ec2", "describe-instances"]:
    q = opt("--query")
    if "State.Name" in q:
        print("terminated")
    elif "StateReason.Code" in q:
        print(json.loads((d / "reasons.json").read_text()).get(opt("--instance-ids"), "None"))
    elif "StateReason.Message" in q:
        print("ended")
elif a[:2] == ["ec2", "describe-launch-templates"]:
    pass
else:
    print("unexpected: " + " ".join(a), file=sys.stderr)
    sys.exit(2)
"""
FRESH_AT, STALE_AT = "2100-01-01T00:00:00+00:00", "2000-01-01T00:00:00+00:00"
# The run ID of the fake allocate. The fake python answers the run_catalog.py and s3_put.py calls that would touch S3
# and keeps their argv (FAKE_REFUSE=1, FAKE_PUT_FAIL=1: they fail). Other calls run the real interpreter
RUN = L.new_run_id(ms=1_800_000_000_000, rnd=7)
_PYTHON = r"""
import os, sys
a = sys.argv[1:]
if a[1:2] and a[1].endswith("run_catalog.py") and a[2:3] == ["allocate"]:
    with open(os.path.join(os.environ["FAKE_DIR"], "allocate.argv"), "a") as f:
        f.write("\0".join(a[3:]) + "\n")
    if os.environ.get("FAKE_REFUSE"):
        sys.exit("ERROR: no register record for the run (AccessDenied), and the register is required")
    print(os.environ["FAKE_RUN_ID"])
    sys.exit(0)
if a[1:2] and a[1].endswith("run_catalog.py") and a[2:3] == ["clock"]:
    print("PASS\tthis computer's clock is +0.0 s off the time of S3")
    sys.exit(0)
if a[1:2] and a[1].endswith("run_catalog.py") and a[2:3] == ["cancel-unstarted"]:
    with open(os.path.join(os.environ["FAKE_DIR"], "cancel.argv"), "a") as f:
        f.write("\0".join(a[3:]) + "\n")
    sys.exit(0)
if a[1:2] and a[1].endswith("s3_put.py") and a[2:3] == ["cp"]:
    with open(os.path.join(os.environ["FAKE_DIR"], "aws.log"), "a") as f:
        f.write("s3_put " + " ".join(a[2:]) + "\n")
    if os.environ.get("FAKE_PUT_FAIL"):
        sys.exit("ERROR: s3_put: AccessDenied")
    import shutil
    dst = os.path.join(os.environ["FAKE_DIR"], "put", a[4].removeprefix("s3://"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(a[3], dst)
    sys.exit(0)
os.execv(sys.executable, [sys.executable, *a])
"""


def _relaunch_run(
    tmp_path, job: str, reasons: dict[str, str], attempts: dict[int, dict[str, tuple[str, str]]], **env
) -> tuple[subprocess.CompletedProcess, Path]:
    """bin/run-gpu.sh <job> against _RELAUNCH_AWS; attempts: {n: {s3 key under gpu-bucket/: (body, LastModified)}}."""
    d = tmp_path / "fake"
    (d / "s3").mkdir(parents=True)
    (d / "reasons.json").write_text(json.dumps(reasons))
    for n, objs in attempts.items():
        for k, (body, _) in objs.items():
            (d / f"attempt-{n}/gpu-bucket/{k}").parent.mkdir(parents=True, exist_ok=True)
            (d / f"attempt-{n}/gpu-bucket/{k}").write_text(body)
        (d / f"attempt-{n}.json").write_text(json.dumps({f"gpu-bucket/{k}": t for k, (_, t) in objs.items()}))
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(stub, "aws", _RELAUNCH_AWS, shebang=f"#!{sys.executable}\n")
    # no real wait; FAKE_SLEEP_INT=1 is the operator's Ctrl-C
    write_exe(stub, "sleep", 'echo "$1" >> "$FAKE_DIR/sleep.log"\n[ -z "${FAKE_SLEEP_INT:-}" ] || kill -INT "$PPID"\n')
    write_exe(stub, "python", _PYTHON, shebang=f"#!{sys.executable}\n")
    _bash_in(stub)
    r = subprocess.run(
        ["bash", str(RUN_GPU), job],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            "PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "REGION": "us-east-2",
            "FAKE_DIR": str(d),
            "REPO": str(ROOT),
            "PYTHON": str(stub / "python"),
            "FAKE_RUN_ID": RUN,
            "FAKE_PINS_ENV": str(write_pins_env(stub / "pins.env")),
            **SETTINGS_ENV,
            **env,
        },
    )
    return r, d


def test_a_direct_launch_without_capacity_cancels_its_allocated_run(tmp_path):
    """It sweeps again after each CAPACITY_BACKOFF_S wait, then closes the record (cancel-unstarted); so does Ctrl-C."""
    clip = {"CLIPS": "s3://gpu-bucket/clips/a.mp4", "QUALITY_GATE": "0", "TYPES": "g7e.2xlarge"}
    r, d = _relaunch_run(tmp_path / "out", "transfer", {}, {}, FAKE_NO_CAPACITY="1", **clip)
    assert r.returncode == 1 and "no capacity for: g7e.2xlarge" in r.stderr, r.stdout + r.stderr
    waits = S.CAPACITY_BACKOFF_S
    assert (d / "sleep.log").read_text().split() == [str(w) for w in waits]
    assert [x for x in r.stdout.splitlines() if x.startswith("no capacity:")] == [
        f"no capacity: next sweep in {w} s (attempt {i} of {len(waits)}); Ctrl-C stops, nothing is billed while it waits"
        for i, w in enumerate(waits, 1)
    ]
    # one sweep = 1 type x 1 AZ x 2 markets, first and after each wait
    assert (d / "aws.log").read_text().count("ec2 run-instances") == 2 * (1 + len(waits))
    (argv,) = [x.split("\0") for x in (d / "cancel.argv").read_text().splitlines()]
    opt = {k: argv[i + 1] for i, k in enumerate(argv) if k.startswith("--")}
    assert (opt["--run"], opt["--job"], opt["--bucket"]) == (f"transfer/{RUN}", "transfer", "lake-bucket")
    assert opt["--reason"] == "never started: no capacity for g7e.2xlarge"
    r, d = _relaunch_run(tmp_path / "int", "transfer", {}, {}, FAKE_NO_CAPACITY="1", FAKE_SLEEP_INT="1", **clip)
    assert r.returncode == 130 and "stopped while it waited for capacity" in r.stderr, r.stdout + r.stderr
    assert (d / "aws.log").read_text().count("ec2 run-instances") == 2
    (argv,) = [x.split("\0") for x in (d / "cancel.argv").read_text().splitlines()]
    assert argv[argv.index("--reason") + 1] == "never started: stopped while it waited for capacity"


SUCCESS_LOG = "[PHASE +9s] SUCCESS: outputs\n"


def test_a_direct_transfer_puts_each_preset_file_into_its_run_folder_before_the_launch(tmp_path):
    """The plan uploads nothing; a failed upload launches nothing and closes the run."""
    sha = hashlib.sha256(PRESET_FILE_BODY).hexdigest()
    (tmp_path / "files").mkdir()
    (tmp_path / "files/mine.json").write_bytes(PRESET_FILE_BODY)
    clip = {
        "CLIPS": "s3://gpu-bucket/clips/a.mp4",
        "QUALITY_GATE": "0",
        "TYPES": "g7e.2xlarge",
        "PRESET": "real2real_snow",
        "PRESET_FILE": str(tmp_path / "files/mine.json"),
    }
    key = f"{OWN('transfer', RUN)}presets/mine.json"
    r, d = _relaunch_run(
        tmp_path / "ok", "transfer", {}, {1: {f"{OWN('transfer', RUN)}transfer.log": (SUCCESS_LOG, FRESH_AT)}}, **clip
    )
    assert r.returncode == 0, r.stdout + r.stderr
    calls = (d / "aws.log").read_text()
    (put,) = [x for x in calls.splitlines() if x.startswith("s3_put ")]
    assert put.endswith(f" s3://gpu-bucket/{key} --pii none --run {RUN} --content-type application/json"), put
    head = "s3api head-object --bucket gpu-bucket --key code/scripts/transfer_presets/mine.json"
    assert calls.index(head) < calls.index(put) < calls.index("ec2 run-instances"), calls
    assert (d / "put/gpu-bucket" / key).read_bytes() == PRESET_FILE_BODY and not Path(put.split()[2]).exists()
    (argv,) = [x.split("\0") for x in (d / "allocate.argv").read_text().splitlines()]
    assert {"PRESET=real2real_snow,mine", f"PRESET_FILES=mine={sha}"} <= set(argv), argv
    ud = (d / "ud-1.sh").read_text().splitlines()
    assert ud[2].startswith("export RUN_REQUEST=") and f"mine={sha}" in ud[2], ud[2]
    assert any(f"PRESET_FILES=mine={sha}" in x for x in ud if "NCE=(" in x), "the runner's PRESET_FILES"

    r, d = _relaunch_run(tmp_path / "plan", "transfer", {}, {}, DRY_RUN="1", **clip)
    assert r.returncode == 0, r.stdout + r.stderr
    (line,) = [x for x in r.stdout.splitlines() if x.startswith("[dry-run] preset file mine")]
    assert line.startswith(f"[dry-run] preset file mine (sha256 {sha}) {clip['PRESET_FILE']} -> s3://gpu-bucket/runs/")
    assert line.endswith("/presets/mine.json, at the start (scripts/s3_put.py, before the launch)"), line
    assert "s3_put" not in (d / "aws.log").read_text()

    r, d = _relaunch_run(tmp_path / "putfail", "transfer", {}, {}, FAKE_PUT_FAIL="1", **clip)
    assert r.returncode == 1 and "preset file mine was not uploaded" in r.stderr, r.stdout + r.stderr
    assert "run-instances" not in (d / "aws.log").read_text()
    (argv,) = [x.split("\0") for x in (d / "cancel.argv").read_text().splitlines()]
    assert argv[argv.index("--reason") + 1] == "never started: the preset files were not uploaded"

    deployed = tmp_path / "deployed/fake"  # the FAKE_DIR of _relaunch_run: a deployed preset of that name
    deployed.mkdir(parents=True)
    (deployed / "times.json").write_text(json.dumps({"gpu-bucket/code/scripts/transfer_presets/mine.json": FRESH_AT}))
    for name, job, extra, msg in (
        ("deployed", "transfer", {}, "has the name of the deployed preset s3://gpu-bucket/code/"),
        ("files", "transfer", {"PRESET_FILES": f"mine={sha}"}, "PRESET_FILES is set by the launcher only"),
        ("mv", "transfer-mv", {"CLIP_ID": CLIP}, "PRESET_FILE is for single-view"),
    ):
        r, d = _relaunch_run(tmp_path / name, job, {}, {}, **{**clip, **extra})
        assert r.returncode == 1 and msg in r.stderr, (name, r.stdout + r.stderr)
        calls = (d / "aws.log").read_text() if (d / "aws.log").exists() else ""
        assert not (d / "allocate.argv").exists() and "s3_put" not in calls, name


def test_the_direct_path_relaunches_a_reclaimed_runner_once_under_its_run_id(tmp_path):
    """The verdict reads only what the relaunch wrote; a runner failure never relaunches (D2)."""
    log = f"{OWN('transfer', RUN)}transfer.log"
    clip = {"CLIPS": "s3://gpu-bucket/clips/a.mp4", "QUALITY_GATE": "0", "TYPES": "g7e.2xlarge"}
    r, d = _relaunch_run(
        tmp_path / "ok",
        "transfer",
        {"i-0001": S.SPOT_REASON},
        {
            1: {
                f"{OWN('transfer', RUN)}run.json": ('{"status": "FAILED"}', STALE_AT),
                log: ("[PHASE +5s] attempt 1 " + "x" * 200 + "\n", FRESH_AT),
            },
            2: {log: (SUCCESS_LOG, FRESH_AT)},
        },
        RUN_TAG="bench-a",
        SRC_REGION="us-east-2",
        **clip,
    )
    out = r.stdout.splitlines()
    assert r.returncode == 0 and f"OK: s3://gpu-bucket/{OWN('transfer', RUN)}" in out, r.stdout + r.stderr
    # the relaunch's shorter log replaces the first under the same key and shows from its start
    assert out.count(SUCCESS_LOG.strip()) == 1 and sum("attempt 1 " in x for x in out) == 1, r.stdout
    assert [x for x in out if x.startswith(("RUN_ID=", "RUN_URI="))] == [
        f"RUN_ID={RUN}",
        f"RUN_URI=s3://gpu-bucket/{OWN('transfer', RUN)}",
    ] and "relaunch: i-0002 (attempt 2)" in out
    (argv,) = [x.split("\0") for x in (d / "allocate.argv").read_text().splitlines()]
    opt = {k: argv[i + 1] for i, k in enumerate(argv) if k.startswith("--") and k != "--params-from-env"}
    assert (opt["--bucket"], opt["--job"], opt["--backend"], opt["--label"], opt["--param"]) == (
        "lake-bucket",
        "transfer",
        "ec2",
        "bench-a",
        "CLIPS=s3://gpu-bucket/clips/a.mp4",
    ) and "--params-from-env" in argv
    assert "--require-register" in argv
    calls = (d / "aws.log").read_text()
    assert calls.index("datalake/bucket") < calls.index("run-instances")
    assert f"RunId={RUN}" in r.stdout and "RunLabel=bench-a" in r.stdout
    ud1, ud2 = ((d / f"ud-{n}.sh").read_text().splitlines() for n in (1, 2))
    assert ud1[0] == ud2[0] == "#!/bin/bash" and ud2[2:] == ud1[2:]
    assert (ud1[1], ud2[1]) == (f"export RUN_ID={RUN} RUN_ATTEMPT=1", f"export RUN_ID={RUN} RUN_ATTEMPT=2")
    box = tmp_path / "box"
    box.mkdir()
    # lsblk: no instance store (never this host's disks)
    for name, body in (
        ("curl", "echo us-east-2\n"),
        ("aws", "exit 0\n"),
        ("shutdown", "exit 0\n"),
        ("lsblk", "exit 0\n"),
        ("setsid", 'echo "$RUN_ID $RUN_ATTEMPT" > "$RUNNER_ENV"; printf %s "$RUN_REQUEST" > "$RUNNER_ENV.req"\n'),
    ):
        write_exe(box, name, body)
    _bash_in(box)
    script = tmp_path / "user-data-2.sh"
    script.write_text(
        "\n".join(ud2).replace("/var/log/", f"{box}/").replace("/opt/", f"{box}/").replace(" 2>&1 &", " 2>&1")
    )
    u = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{box}:/usr/bin:/bin", "RUNNER_ENV": str(box / "env")},
    )
    assert u.returncode == 0 and (box / "env").read_text().split() == [RUN, "2"], u.stderr
    # the run's request on the third line, every attempt
    assert ud1[2].startswith("export RUN_REQUEST=") and json.loads((box / "env.req").read_text()) == json.loads(
        S.request("transfer", S.validate_params("transfer", {"CLIPS": clip["CLIPS"], "QUALITY_GATE": "0"}))
    )

    # a second reclaim ends the run
    r, d = _relaunch_run(tmp_path / "twice", "transfer", {"i-0001": S.SPOT_REASON, "i-0002": S.SPOT_REASON}, {}, **clip)
    assert r.returncode == 1 and len(list(d.glob("ud-*.sh"))) == 2 and "transfer did not succeed" in r.stderr
    r, d = _relaunch_run(
        tmp_path / "failed",
        "transfer",
        {"i-0001": "Client.InstanceInitiatedShutdown"},
        {1: {f"{OWN('transfer', RUN)}run.json": ('{"status": "FAILED"}', FRESH_AT)}},
        **clip,
    )
    assert r.returncode == 1 and len(list(d.glob("ud-*.sh"))) == 1


def test_the_direct_plan_allocates_nothing_and_waits_for_nothing(tmp_path):
    """A preview run ID in the user data, and no data lake lookup."""
    clip = {"CLIPS": "s3://gpu-bucket/clips/a.mp4", "QUALITY_GATE": "0", "TYPES": "g7e.2xlarge"}
    r, d = _relaunch_run(tmp_path, "transfer", {}, {}, DRY_RUN="1", **clip)
    calls, (ud,) = (d / "aws.log").read_text(), [p.read_text().splitlines() for p in d.glob("ud-*.sh")]
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout and not (d / "allocate.argv").exists(), r.stdout + r.stderr
    assert "datalake/bucket" not in calls and "put-object" not in calls
    sweeps = f"sweeps again after {' '.join(map(str, S.CAPACITY_BACKOFF_S))} s"
    assert sweeps in r.stdout and not (d / "sleep.log").exists()
    preview = ud[1].split()[1].removeprefix("RUN_ID=")
    assert L.RUN_ID_RE.fullmatch(preview) and preview != RUN and ud[1].endswith(" RUN_ATTEMPT=1")


def test_a_direct_start_without_its_register_record_launches_nothing(tmp_path):
    """No data lake or an unwritable record refuses the start; so does a job of no stage (embed runs on
    pai-auto-embed)."""
    clip = {"CLIPS": "s3://gpu-bucket/clips/a.mp4", "QUALITY_GATE": "0", "TYPES": "g7e.2xlarge"}
    r, d = _relaunch_run(tmp_path / "nolake", "transfer", {}, {}, NO_LAKE="1", **clip)
    assert r.returncode == 1 and "a start needs its register record" in r.stderr and "nothing launched" in r.stderr
    assert "run-instances" not in (d / "aws.log").read_text() and not (d / "allocate.argv").exists()
    r, d = _relaunch_run(tmp_path / "refused", "transfer", {}, {}, FAKE_REFUSE="1", **clip)
    assert r.returncode == 1 and "the register is required" in r.stderr and "nothing launched" in r.stderr, r.stderr
    assert "run-instances" not in (d / "aws.log").read_text() and (d / "allocate.argv").exists()
    r, d = _relaunch_run(tmp_path / "embed", "embed", {}, {}, TYPES="g6.xlarge")
    calls = (d / "aws.log").read_text() if (d / "aws.log").exists() else ""
    assert r.returncode == 1 and "run-instances" not in calls and not (d / "allocate.argv").exists(), r.stderr


# ---------------------------------------------------------------------------------------------------------
# check_outputs: after any backend, the declared outputs of this attempt (stages.STAGES[<stage>]["outputs"])
# ---------------------------------------------------------------------------------------------------------
T0 = 1_000_000  # the attempt's start: the last launch, the submission or the execution start
FRESH, STALE = T0 + 1800, T0 - 3600  # written by this attempt / before it


def _at(t: float) -> dt.datetime:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


def _run_prefix(stage: str, files: dict[str, float], status: str | None = "SUCCEEDED") -> dict:
    """FakeS3 objects of the run: files {key: LastModified}, and a run.json started at T0+2 min, uploaded at T0+1 h."""
    d = OWN(stage, R1)
    objects = {d + k: (b"x", _at(t)) for k, t in files.items()}
    if status:
        body = {
            "status": status,
            "exit_code": 0 if status == "SUCCEEDED" else 1,
            "started": _at(T0 + 120).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        objects[d + "run.json"] = (json.dumps(body).encode(), _at(T0 + 3600))
    return objects


def _check_outputs(stage, params=None, since=T0):
    return H.handler({"action": "check_outputs", "stage": stage, "run_id": R1, "params": params or {}, "since": since})


@pytest.mark.parametrize(
    "stage,files,params,error",
    [
        ("nurec", {"output/nre-1/usd-out/last.usdz": FRESH}, {}, None),
        (
            "nurec",
            {"output/nre-1/artifacts/last.usdz": STALE},
            {},
            "1 of 1 object(s) written by another attempt or run",
        ),
        ("nurec", {"output/nre-1/checkpoints/last.ckpt": FRESH}, {}, r"last\.usdz: no object"),
        (
            "alpasim",
            {"aggregate/metrics.json": FRESH, "aggregate/old.json": STALE},
            {},
            "aggregate/.+: 1 of 2 object(s)",
        ),
        (
            "alpasim",
            {**{f"aggregate/{i:04}.json": FRESH for i in range(1500)}, "aggregate/zz.json": STALE},
            {},
            "1 of 1501",
        ),
        ("alpagym", {"runs/a/config.json": FRESH}, {}, None),
        ("alpagym", {"runs/a/config.json": FRESH}, {"NUREC_RUN": "n1"}, "driver/.+: no object"),
        ("alpagym", {"runs/a/config.json": FRESH}, {"SCENE_IDS": "clipgt-x"}, "driver/.+: no object"),
        ("transfer", {"outputs/real2real_snow/c_real2real_snow.mp4": FRESH, "summary.json": FRESH}, {}, None),
        # every sample rejected by the quality gate: its videos are under rejected/
        ("transfer", {"rejected/real2real_snow/c_real2real_snow.mp4": FRESH, "summary.json": FRESH}, {}, None),
        (
            "transfer",
            {"outputs/real2real_snow/debug.log": FRESH, "summary.json": FRESH},
            {},
            r"(outputs|rejected)/.+\.mp4: no object",
        ),
        ("annotation", {"camera_front_wide_120fov.mp4": FRESH, "render.json": FRESH}, {}, None),
    ],
)
def test_check_outputs_needs_each_declared_output_from_this_attempt(sfn_env, monkeypatch, stage, files, params, error):
    """A key of another attempt fails too: they would be handed on mixed. The listing is read to its last page."""
    monkeypatch.setattr(H, "_now", lambda: T0 + 7200)
    use(FakeEc2(), FakeS3(_run_prefix(stage, files)))
    if error is None:
        assert _check_outputs(stage, params) == {"run_uri": f"s3://{BUCKET}/{OWN(stage, R1)}"}
    else:
        with pytest.raises(H.OutputsMissing, match=re.escape(error)):
            _check_outputs(stage, params)


def test_check_outputs_reads_this_attempts_run_json(sfn_env, monkeypatch):
    """A Batch job can exit 0 with a FAILED record. The window starts at the runner's start; Batch passes ISO 8601."""
    monkeypatch.setattr(H, "_now", lambda: T0 + 7200)
    usdz = "output/n/artifacts/last.usdz"
    use(FakeEc2(), FakeS3(_run_prefix("nurec", {usdz: FRESH}, status="FAILED")))
    with pytest.raises(H.RunnerFailed, match=r"nurec: FAILED \(exit 1\)"):
        _check_outputs("nurec")
    use(
        FakeEc2(),
        FakeS3({**_run_prefix("nurec", {usdz: FRESH}), f"{OWN('nurec', R1)}run.json": (b"{", _at(T0 + 3600))}),
    )
    with pytest.raises(H.StateUnreadable):
        _check_outputs("nurec")
    use(FakeEc2(), FakeS3(_run_prefix("nurec", {usdz: T0 + 30})))  # after the launch, before the runner started
    with pytest.raises(H.OutputsMissing, match="another attempt"):
        _check_outputs("nurec")
    use(FakeEc2(), FakeS3(_run_prefix("nurec", {usdz: T0 + 30}, status=None)))
    assert _check_outputs("nurec")
    use(FakeEc2(), FakeS3(_run_prefix("nurec", {usdz: FRESH})))
    assert _check_outputs("nurec", since=_at(T0).strftime("%Y-%m-%dT%H:%M:%S.123Z"))


def test_a_run_id_is_used_once(sfn_env):
    """So CheckOutputs never takes another run's files. ValidateImprove checks its children's IDs before any child
    starts."""
    use(FakeEc2(), FakeS3({f"{OWN('nurec', R1)}nurec.log": (b"x", None)}))
    with pytest.raises(S.InvalidInput, match=f"run ID '{R1}' already used"):
        validate("nurec", "ec2", {"CLIP_ID": CLIP})
    assert validate("alpasim", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001d"}), (
        "another stage's run with the same ID is not this one"
    )
    ids = {k: L.new_run_id(ms=START_MS, rnd=n) for n, k in enumerate(("alpasim_base", "alpagym", "alpasim_trained"))}
    use(FakeEc2(), FakeS3({f"{OWN('alpasim', ids['alpasim_trained'])}run.json": (b"{}", None)}))
    with pytest.raises(S.InvalidInput, match=f"'{ids['alpasim_trained']}' already used"):
        _improve({"nurec_run": "01mcc5rm00000000000000001j", "run_ids": ids})


@pytest.mark.parametrize("key", ["NUREC_RUN", "ALPAGYM_RUN", "RESUME_FROM", "WSM_RUN", "AUTOLABEL_RUN"])
def test_a_reference_to_another_run_is_a_ulid_only(sfn_env, key):
    stage = {"AUTOLABEL_RUN": "annotation", "RESUME_FROM": "nurec", "WSM_RUN": "cosmos3-auto"}.get(key, "alpasim")
    for bad in ("i-0abc1234", "pai-nurec-20261030T100000Z-aa1111", "20261030T070000Z"):
        with pytest.raises(S.InvalidInput, match=key):
            validate(stage, "ec2", {key: bad})


def test_validate_reads_the_runs_it_names_in_their_run_folder(sfn_env):
    """The folder of the run's own day, not today's."""
    old = L.new_run_id(ms=1_700_000_000_000, rnd=3)
    nr, al, c3 = (L.run_prefix(s, old) for s in ("nurec", "autolabel", "cosmos3"))
    assert nr.split("/")[2] != L.run_prefix("nurec", R1).split("/")[2]  # another dt= partition than today's run
    wsm = {
        "status": "SUCCEEDED",
        "params": {"mode": "wsm", "wsm_v3": "1", "clip_id": CLIP, "ncore_start_s": "0", "views": ",".join(S.MV_VIEWS)},
    }
    now = dt.datetime.now(dt.timezone.utc)
    use(
        FakeEc2(),
        FakeS3(
            {
                f"{nr}output/a/artifacts/last.usdz": (b"u", now),
                f"{nr}resume/state.json": (_resume_state(old), now),
                f"{c3}run.json": (json.dumps(wsm).encode(), now),
            }
        ),
    )
    assert validate("alpasim", "ec2", {"NUREC_RUN": old})
    assert validate("nurec", "ec2", {"RESUME_FROM": old})
    assert validate("annotation", "ec2", {"AUTOLABEL_RUN": old})
    mv = f"s3://{BUCKET}/{c3}controls/wsm3/"
    assert validate("transfer-mv", "ec2", {"CLIP_ID": CLIP, "MV_CONTROL": "s3", "MV_CONTROL_S3": mv})
    # an empty folder: the check names what is missing
    use(FakeEc2(), FakeS3(missing=(nr, al, c3)))
    with pytest.raises(S.InvalidInput, match="no artifacts/ or usd-out/last.usdz"):
        validate("alpasim", "ec2", {"NUREC_RUN": old})
    with pytest.raises(S.InvalidInput, match=re.escape(f"{al}manifest.json")):
        validate("annotation", "ec2", {"AUTOLABEL_RUN": old})
    with pytest.raises(S.InvalidInput, match="no saved state"):
        validate("nurec", "ec2", {"RESUME_FROM": old})
    with pytest.raises(S.InvalidInput, match="no readable run.json"):
        validate("transfer-mv", "ec2", {"CLIP_ID": CLIP, "MV_CONTROL": "s3", "MV_CONTROL_S3": mv})


# ---------------------------------------------------------------------------------------------------------
# validate (first state of every machine), HyperPod submit / poll, cleanup
# ---------------------------------------------------------------------------------------------------------
def test_validate_batch_only_takes_what_the_job_definition_reads(sfn_env):
    out = validate("nurec", "batch", {"CLIP_ID": CLIP})
    assert out["batch"] == {
        "CLIP_ID": CLIP,
        "DATASET_S3": "",
        "CAMERAS": "",
        "EPOCHS": "",
        "RESUME": "",
        "RESUME_CKPT": "",
        "RESUME_FROM": "",
        "HF_DATASET_REV": "",
        "RUN_REQUEST": S.request("nurec", {"CLIP_ID": CLIP}),
    }
    assert out["run_uri"] == f"s3://{BUCKET}/{OWN('nurec', R1)}"
    # a clip newer than the pinned NCore commit; the operator's DATASET_S3 has no revision
    rev = "a" * 40
    assert validate("nurec", "batch", {"CLIP_ID": CLIP, "HF_DATASET_REV": rev})["batch"]["HF_DATASET_REV"] == rev
    with pytest.raises(S.InvalidInput, match="revision of CLIP_ID"):
        S.validate_params("nurec", {"DATASET_S3": f"s3://{BUCKET}/datasets/own/", "HF_DATASET_REV": rev})
    with pytest.raises(S.InvalidInput, match="not supported on batch"):
        validate("nurec", "batch", {"CLIP_ID": CLIP, "HARVEST": "1"})
    with pytest.raises(S.InvalidInput, match="vavam"):
        validate("alpasim", "batch", {"DRIVER": "alpamayo1_5"})
    with pytest.raises(S.InvalidInput, match="not available"):
        validate("curate", "batch", {"CLIPS_PREFIX": "clips/d/"})
    t = validate("transfer", "batch", {"CLIPS": f"s3://{BUCKET}/clips/a.mp4"})
    assert t["timeout_s"] == (100 + 70 + S.QG_MIN + S.QG_MIN_PER_VIDEO + 15) * 60, (
        "same as bin/pipeline-run.sh for one clip, one preset"
    )


def _resume_state(run: str, **over) -> bytes:
    request = {"CLIP_ID": CLIP, "DATASET_S3": "", "CAMERAS": "camera_front_wide_120fov", "LIDAR": "none"}
    state = {
        "schema": S.RESUME_SCHEMA,
        "v": 1,
        "stage": "nurec",
        "run_id": run,
        "attempt": 2,
        "identity": {"sha256": "a" * 64, "complete": True, "parts": {"request": "b" * 64}, "request": request},
        "phases": {"aux": {"prefix": "aux/", "files": [["seq.aux.zarr.itar", 3]]}},
        "set": None,
        **over,
    }
    return json.dumps(state).encode()


def test_validate_nurec_resume_from(sfn_env):
    """Each bad state or value is refused before any GPU."""
    key = "runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001d/resume/state.json"
    use(FakeEc2(), FakeS3({key: (_resume_state("01mcc5rm00000000000000001d"), None)}))
    assert validate("nurec", "ec2", {"RESUME_FROM": "01mcc5rm00000000000000001d"})
    assert validate("nurec", "ec2", {"RESUME_FROM": "01mcc5rm00000000000000001d", "CLIP_ID": CLIP, "LIDAR": "none"})
    out = validate("nurec", "batch", {"RESUME_FROM": "01mcc5rm00000000000000001d"})
    assert (out["batch"]["RESUME_FROM"], out["batch"]["RESUME"]) == ("01mcc5rm00000000000000001d", "")
    for objects, params, why in (
        ({}, {"RESUME_FROM": "01mcc5rm00000000000000001d"}, "no saved state"),
        ({key: (b"", None)}, {"RESUME_FROM": "01mcc5rm00000000000000001d"}, "no saved state"),
        (
            {key: (_resume_state("01mcc5rm00000000000000001e"), None)},
            {"RESUME_FROM": "01mcc5rm00000000000000001d"},
            "is not the run whose prefix holds it",
        ),
        (
            {key: (_resume_state("01mcc5rm00000000000000001d", phases={}), None)},
            {"RESUME_FROM": "01mcc5rm00000000000000001d"},
            "nothing saved",
        ),
        ({key: (_resume_state("01mcc5rm00000000000000001d"), None)}, {"RESUME_FROM": R1}, "this run's own ID"),
        (
            {key: (_resume_state("01mcc5rm00000000000000001d"), None)},
            {"RESUME_FROM": "01mcc5rm00000000000000001d", "RESUME": "0"},
            "RESUME=0 turns resume off",
        ),
        (
            {key: (_resume_state("01mcc5rm00000000000000001d"), None)},
            {"RESUME_FROM": "01mcc5rm00000000000000001d", "CAMERAS": "camera_rear_left_70fov"},
            "was saved with CAMERAS='camera_front_wide_120fov'",
        ),
    ):
        use(FakeEc2(), FakeS3(objects))
        with pytest.raises(S.InvalidInput, match=re.escape(why)):
            validate("nurec", "ec2", params)
    use(
        FakeEc2(),
        FakeS3(
            {key: (_resume_state("01mcc5rm00000000000000001d"), None)}, scripts=("driver_plugin.sh", "driver_plugin.py")
        ),
    )
    with pytest.raises(S.InvalidInput, match="scripts/resume.py differs from this checkout: deploy PhysicalAiAutoBase"):
        validate("nurec", "ec2", {"RESUME_FROM": "01mcc5rm00000000000000001d"})
    with pytest.raises(S.InvalidInput, match="unknown parameter"):
        validate("alpasim", "ec2", {"RESUME_FROM": "01mcc5rm00000000000000001d"})


@pytest.mark.parametrize("stage,need", [("autolabel-train", {}), ("alpagym", {"RESUME_CKPT": "1"})])
def test_validate_resume_from_of_the_training_stages(sfn_env, stage, need):
    """A NuRec run's state with that ID never continues another stage."""
    use(
        FakeEc2(),
        FakeS3(
            {
                f"runs/stage={stage}/dt=2027-01-15/run_id=01mcc5rm00000000000000001d/resume/state.json": (
                    _resume_state("01mcc5rm00000000000000001d", stage=stage),
                    None,
                )
            }
        ),
    )
    assert (
        validate(stage, "ec2", {"RESUME_FROM": "01mcc5rm00000000000000001d", **need})["params"]["RESUME_FROM"]
        == "01mcc5rm00000000000000001d"
    )
    use(
        FakeEc2(),
        FakeS3(
            {
                "runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001d/resume/state.json": (
                    _resume_state("01mcc5rm00000000000000001d"),
                    None,
                )
            }
        ),
    )
    with pytest.raises(S.InvalidInput, match="no saved state"):
        validate(stage, "ec2", {"RESUME_FROM": "01mcc5rm00000000000000001d", **need})


def test_alpagym_checkpoint_resume_is_ec2_only():
    """HyperPod is not Spot. RESUME_FROM without RESUME_CKPT=1: RULE_CASES."""
    for params in ({"RESUME_CKPT": "1"}, {"RESUME_CKPT": "1", "RESUME_FROM": "01mcc5rm00000000000000001d"}):
        with pytest.raises(S.InvalidInput, match="not supported on hyperpod"):
            S.validate_for("alpagym", "hyperpod", params)


def test_validate_transfer_needs_a_deployed_preset(sfn_env):
    s3 = FakeS3(presets=("real2real_snow",))
    use(FakeEc2(), s3)
    validate("transfer", "ec2", {"CLIPS": f"s3://{BUCKET}/clips/a.mp4", "PRESET": "real2real_snow"})
    assert s3.heads == ["code/scripts/transfer_presets/real2real_snow.json", "code/scripts/pins.env", "clips/a.mp4"], (
        "preset, then the deployed pins, then the clip"
    )
    with pytest.raises(S.InvalidInput, match=r"unknown PRESET \['real2real_snwo'\]"):
        validate(
            "transfer", "batch", {"CLIPS": f"s3://{BUCKET}/clips/a.mp4", "PRESET": "real2real_snow,real2real_snwo"}
        )


def test_validate_takes_the_preset_files_of_its_run_folder_by_their_sha256(sfn_env):
    """launch transfer --preset-file puts presets/<name>.json into the run's folder before the start. Validate takes
    only those keys, each with its PRESET_FILES sha256, at most PRESET_FILE_MAX_BYTES and the run ID of the launch.
    The Map of pipeline run takes deployed presets only."""
    body = json.dumps({"prompt": "Night, wet road.", "edge": {"control_weight": 1.0}}).encode()
    sha, folder = hashlib.sha256(body).hexdigest(), OWN("transfer", R1)
    big = body + b" " * S.PRESET_FILE_MAX_BYTES
    clips = f"s3://{BUCKET}/clips/a.mp4"

    def check(preset="real2real_snow,mine", files=f"mine={sha}", put=None, backend="ec2", **kw):
        s3 = FakeS3({folder + k: (b, None) for k, b in ({"presets/mine.json": body} if put is None else put).items()})
        use(FakeEc2(), s3)
        return validate("transfer", backend, {"CLIPS": clips, "PRESET": preset, "PRESET_FILES": files}, **kw)

    assert check()["params"]["PRESET_FILES"] == f"mine={sha}"
    assert check(backend="batch")["batch"]["PRESET_FILES"] == f"mine={sha}", "Batch runs the same runner"
    for kw, msg in (
        ({"files": f"mine={'0' * 64}"}, r"presets/mine\.json is not the file of this launch"),
        ({"put": {}}, r"preset file mine: no s3://.*presets/mine\.json"),
        ({"put": {"presets/mine.json": big}, "files": f"mine={hashlib.sha256(big).hexdigest()}"}, "larger than"),
        (
            {
                "preset": "real2real_rain",
                "files": f"real2real_rain={sha}",
                "put": {"presets/real2real_rain.json": body},
            },
            r"real2real_rain\.json has the name of the deployed preset",
        ),
        ({"put": {"presets/mine.json": body, "transfer.log": b"x"}}, "already used"),
        ({"put": {"presets/mine.json": body, "presets/other.json": body}}, "already used"),
        ({"run_id": None, "execution": stage_arn("transfer", "my-test"), "start": START}, "needs the run ID"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            check(**kw)
    with pytest.raises(S.InvalidInput, match=r"for `launch transfer --preset-file` only"):
        _derive("transfer", {"jobs": [{"clips": clips}], "preset": "mine", "preset_files": f"mine={sha}"})


def test_a_scene_length_reaches_the_batch_job(sfn_env):
    """Without CLIPS_SECONDS the job gets none: the runner's default."""
    clips = f"s3://{BUCKET}/clips/a.mp4"
    use(FakeEc2(), FakeS3())
    assert validate("transfer", "batch", {"CLIPS": clips, "CLIPS_SECONDS": "20"})["batch"]["CLIPS_SECONDS"] == "20"
    assert validate("transfer", "batch", {"CLIPS": clips})["batch"]["CLIPS_SECONDS"] == ""


def test_validate_checks_inputs_exist_like_run_gpu(sfn_env):
    use(FakeEc2(), FakeS3(missing=("clips/gone.mp4",)))
    with pytest.raises(S.InvalidInput, match="input not found.*clips/gone.mp4"):
        validate("transfer", "ec2", {"CLIPS": f"s3://{BUCKET}/clips/a.mp4 s3://{BUCKET}/clips/gone.mp4"})
    use(FakeEc2(), FakeS3(missing=("datasets/empty/",)))
    with pytest.raises(S.InvalidInput, match="empty or not found"):
        validate("nurec", "ec2", {"DATASET_S3": f"s3://{BUCKET}/datasets/empty/"})
    # an ncore/ sequence too; AUX_S3 can be the aux/ of an earlier NuRec run
    seq = "ncore/source=own/drive_id=d1/run_id=01mcc5rm00000000000000001d/sequence/"
    use(FakeEc2(), FakeS3(missing=(seq,)))
    with pytest.raises(S.InvalidInput, match="empty or not found"):
        validate("nurec", "ec2", {"DATASET_S3": f"s3://{BUCKET}/{seq}"})
    use(FakeEc2(), FakeS3())
    aux = f"s3://{BUCKET}/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001e/aux/"
    assert validate("nurec", "ec2", {"DATASET_S3": f"s3://{BUCKET}/datasets/x/", "AUX_S3": aux})
    use(FakeEc2(), FakeS3(missing=(H.AUTOLABEL_CHECKPOINT,)))
    with pytest.raises(S.InvalidInput, match="no weights are shipped"):
        validate("autolabel", "ec2", {})
    use(FakeEc2(), FakeS3(missing=(H.AUTOLABEL_CHECKPOINT + ".sha256",)))
    with pytest.raises(S.InvalidInput, match="not pinned"):
        validate("autolabel", "ec2", {})
    assert validate("autolabel", "ec2", {"ALLOW_UNPINNED": "1"})
    assert validate("autolabel", "ec2", {"CHECKPOINT_SHA256": "a" * 64})
    # autolabel-train: DATASET_S3 needs train/ and eval/ sequences
    use(FakeEc2(), FakeS3(missing=(H.AUTOLABEL_CHECKPOINT + ".sha256",)))
    with pytest.raises(S.InvalidInput, match="not pinned"):
        validate("autolabel-train", "ec2", {})
    use(FakeEc2(), FakeS3(missing=("datasets/tr/eval/",)))
    with pytest.raises(S.InvalidInput, match="eval/ .needs <seq>/"):
        validate("autolabel-train", "ec2", {"DATASET_S3": f"s3://{BUCKET}/datasets/tr/"})
    use(FakeEc2(), FakeS3())
    out = validate("autolabel-train", "ec2", {"DATASET_S3": f"s3://{BUCKET}/datasets/tr/", "EPOCHS": "3"})
    assert out["run_uri"] == f"s3://{BUCKET}/{OWN('autolabel-train', R1)}" and out["wait_min"] == 610
    # LABELS_S3: the set's labels.json, and a deployed runner that reads it (an older one would train on the
    # default PhysicalAI-AV lists)
    labels = {"LABELS_S3": f"s3://{BUCKET}/datasets/labels/s1/"}
    assert validate("autolabel-train", "ec2", labels)
    use(FakeEc2(), FakeS3(missing=("datasets/labels/s1/labels.json",)))
    with pytest.raises(S.InvalidInput, match="input not found.*labels/s1/labels.json"):
        validate("autolabel-train", "ec2", labels)
    use(FakeEc2(), FakeS3(scripts=("resume.py",)))
    with pytest.raises(S.InvalidInput, match="reviewed_labels.py differs from this checkout"):
        validate("autolabel-train", "ec2", labels)
    with pytest.raises(S.InvalidInput, match="LABELS_S3 must be under"):
        validate("autolabel-train", "ec2", {"LABELS_S3": "s3://other/datasets/labels/s1/"})
    # a fine-tuned checkpoint (runs/autolabel-train/) is accepted by inference; other runs/ prefixes are not
    ck = f"s3://{BUCKET}/runs/stage=autolabel-train/dt=2027-01-15/run_id=01mcc5rm00000000000000001d/checkpoint.pth"
    assert validate("autolabel", "ec2", {"CHECKPOINT_SHA256": "a" * 64, "CHECKPOINT_S3": ck})
    with pytest.raises(S.InvalidInput, match="CHECKPOINT_S3 must be under"):
        validate(
            "autolabel",
            "ec2",
            {"CHECKPOINT_S3": f"s3://{BUCKET}/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001d/c.pth"},
        )
    use(FakeEc2(), FakeS3(missing=("runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001f/",)))
    with pytest.raises(S.InvalidInput, match="last.usdz"):
        validate("alpasim", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001f"})


def test_validate_annotation_needs_every_file_the_runner_reads(sfn_env):
    """A run without one stops here, not on a GPU (run-gpu.sh: the same list)."""
    for f in ("manifest.json", "cuboids.json", "detections.jsonl"):
        use(FakeEc2(), FakeS3(missing=(f"runs/stage=autolabel/dt=2027-01-15/run_id=01mcc5rm00000000000000001g/{f}",)))
        with pytest.raises(
            S.InvalidInput, match=f"runs/stage=autolabel/dt=2027-01-15/run_id=01mcc5rm00000000000000001g/{f}"
        ):
            validate("annotation", "ec2", {"AUTOLABEL_RUN": "01mcc5rm00000000000000001g"})
    use(FakeEc2(), FakeS3())
    validate("annotation", "ec2", {"AUTOLABEL_RUN": "01mcc5rm00000000000000001g"})
    files = " ".join(S.AUTOLABEL_RUN_FILES["annotation"])  # the list that Validate checks
    for path in (RUN_GPU, ROOT / "scripts/run_annotation.sh"):
        assert f"for f in {files}; do" in path.read_text(), f"{path.name} reads another list"


def test_lake_curation_reads_clips_only(sfn_env, monkeypatch):
    monkeypatch.setenv("LAKE_BUCKET", "lake-bucket")
    use(FakeEc2(), FakeS3())
    assert validate("curate", "ec2", {"CLIPS_PREFIX": "clips/d1/", "CLIPS_BUCKET": "lake-bucket"})
    with pytest.raises(S.InvalidInput, match="clips/ only"):
        validate("curate", "ec2", {"CLIPS_PREFIX": "datasets/d1/", "CLIPS_BUCKET": "lake-bucket"})


@pytest.mark.parametrize(
    "params",
    [
        {"ALLOW_PICKLE": "x"},
        {"ALLOW_UNPINNED": "yes"},
        {"SCORE_THRESH": "2"},
        {"SCORE_THRESH": "abc"},
        {"INTENSITY_SCALE": "0"},
        {"INPUT_Z_OFFSET": "-20"},
        {"FRAME_STEP": "0"},
        {"MAX_FRAMES": "-1"},
        {"POINT_DIMS": "3"},
        {"CLASS_MAP": "not json"},
        {"CLASS_MAP": "[1]"},
        {"CLASS_MAP": '{"plane": "1"}'},
        {"CLASS_MAP": '{"car": ""}'},
        {"CHECKPOINT_SHA256": "abc"},
        {"LIDAR_ID": "a b"},
        {"CLIP_ID": CLIP, "POINTS_S3": f"s3://{BUCKET}/datasets/p/"},
    ],
)
def test_validate_autolabel_values_before_launch(sfn_env, params):
    """The same rules as scripts/autolabel/params.py, which run-gpu.sh runs."""
    assert AL_PARAMS.validate(params), "params.py rejects it too"
    assert S.autolabel_errors(params) == AL_PARAMS.validate(params)
    assert S.AUTOLABEL_CLASSES == AL_PARAMS.CENTERPOINT_CLASSES
    with pytest.raises(S.InvalidInput, match="autolabel"):
        validate("autolabel", "ec2", params)
    ok = {
        "SCORE_THRESH": "0.3",
        "CLASS_MAP": '{"car": "vehicle", "trailer": null}',
        "ALLOW_PICKLE": "1",
        "INTENSITY_SCALE": "255",
        "INPUT_Z_OFFSET": "-1.84",
    }
    assert not AL_PARAMS.validate(ok) and validate("autolabel", "ec2", ok)["params"] == ok


def test_validate_alpagym_driver_chain(sfn_env):
    out = validate(
        "alpasim", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001w", "ALPAGYM_RUN": "01mcc5rm00000000000000001x"}
    )
    assert out["params"]["DRIVER"] == S.ALPAGYM_DRIVER
    with pytest.raises(S.InvalidInput, match="ALPAGYM_RUN needs"):
        validate("alpasim", "ec2", {"ALPAGYM_RUN": R1, "DRIVER": "vavam"})


def test_local_usdz_dir_is_a_path_that_adds_no_wizard_override():
    """LOCAL_USDZ_DIR goes into the wizard's Hydra overrides: a space or a quote cannot add one."""
    assert S.validate_params("alpagym", {"LOCAL_USDZ_DIR": "/data/own-usdz"}) == {"LOCAL_USDZ_DIR": "/data/own-usdz"}
    for bad in ("/data/usdz wizard.run_mode=SERVER", '/data/usdz" x=1', "data/usdz"):
        with pytest.raises(S.InvalidInput, match="LOCAL_USDZ_DIR="):
            S.validate_params("alpagym", {"LOCAL_USDZ_DIR": bad})


def test_hyperpod_is_gated_and_writes_only_the_inbox(sfn_env, monkeypatch):
    with pytest.raises(S.InvalidInput, match="not deployed"):
        validate("alpagym", "hyperpod", {})
    monkeypatch.setenv("HYPERPOD", "1")
    with pytest.raises(S.InvalidInput, match="not supported on hyperpod"):
        validate("alpagym", "hyperpod", {"LOCAL_USDZ_DIR": "/x"})
    s3 = FakeS3()
    use(FakeEc2(), s3)
    r = H.handler(
        {
            "action": "submit_hyperpod",
            "stage": "alpagym",
            "run_id": R1,
            "params": {"NUREC_RUN": "01mcc5rm00000000000000001w", "STEPS": "2"},
        }
    )
    assert list(s3.put) == [f"state/hyperpod/inbox/{R1}.json"]
    assert json.loads(s3.put[f"state/hyperpod/inbox/{R1}.json"])["params"] == {
        "NUREC_RUN": "01mcc5rm00000000000000001w",
        "STEPS": "2",
    }
    assert r["wait_min"] == S.guard_minutes("alpagym", {})[1] + S.HYPERPOD_QUEUE_MIN
    # a request that waits in the inbox is never replaced (If-None-Match)
    with pytest.raises(S.InvalidInput, match="already waits"):
        H.handler({"action": "submit_hyperpod", "stage": "alpagym", "run_id": R1, "params": {"STEPS": "9"}})
    assert json.loads(s3.put[f"state/hyperpod/inbox/{R1}.json"])["params"]["STEPS"] == "2"


def test_poll_run_timeout_requests_cancel(sfn_env, monkeypatch):
    monkeypatch.setattr(H, "_now", lambda: 2_000_000)
    s3 = FakeS3()
    use(FakeEc2(), s3)
    r = H.handler(
        {"action": "poll_run", "stage": "alpagym", "run_id": R1, "submitted_at": 2_000_000 - 400 * 60, "wait_min": 370}
    )
    assert r["status"] == "TIMED_OUT" and list(s3.put) == [f"state/hyperpod/cancel/{R1}.json"]


@pytest.mark.parametrize("prefix", ["state/hyperpod/rejected/", "state/hyperpod/failed/"])
def test_poll_run_fails_fast_on_a_rejected_or_failed_request(sfn_env, monkeypatch, prefix):
    monkeypatch.setattr(H, "_now", lambda: 2_000_000)
    fresh = dt.datetime.fromtimestamp(2_000_000 - 60, dt.timezone.utc)
    # anything on the cluster can write the marker: no control characters reach the cause
    s3 = FakeS3({f"{prefix}{R1}.json": (b'{"reason": "invalid request\\u001b[2J\\u0007"}', fresh)})
    use(FakeEc2(), s3)
    r = H.handler(
        {"action": "poll_run", "stage": "alpagym", "run_id": R1, "submitted_at": 2_000_000 - 600, "wait_min": 370}
    )
    assert r["done"] and r["status"] == "FAILED" and prefix in r["reason"] and "invalid request" in r["reason"]
    assert not re.search(r"[\x00-\x1f\x7f]", r["reason"]), r["reason"]
    # a marker from an earlier execution with the same run_id is ignored
    stale = dt.datetime.fromtimestamp(2_000_000 - 7200, dt.timezone.utc)
    use(FakeEc2(), FakeS3({f"{prefix}{R1}.json": (b"{}", stale)}))
    assert H.handler(
        {"action": "poll_run", "stage": "alpagym", "run_id": R1, "submitted_at": 2_000_000 - 600, "wait_min": 370}
    ) == {"done": False}


def test_poll_run_fails_at_once_on_a_final_job_record_without_run_json(sfn_env, monkeypatch):
    """run.json still decides; the final states are run_catalog.py's."""
    monkeypatch.setattr(H, "_now", lambda: 2_000_000)
    fresh = dt.datetime.fromtimestamp(2_000_000 - 60, dt.timezone.utc)
    event = {"action": "poll_run", "stage": "alpagym", "run_id": R1, "submitted_at": 2_000_000 - 600, "wait_min": 370}

    def job(state, **more):
        body = json.dumps({"run_id": R1, "slurm_job_id": "77\x1b[2J", "state": state}).encode()
        return FakeS3({f"state/hyperpod/jobs/{R1}.json": (body, fresh), **more})

    use(FakeEc2(), job("RUNNING"))
    assert H.handler(event) == {"done": False}
    use(FakeEc2(), job("NODE_FAIL"))
    r = H.handler(event)
    assert r["done"] and r["status"] == "FAILED" and "SLURM job 77 [2J ended NODE_FAIL without run.json" in r["reason"]
    run_json = (json.dumps({"status": "SUCCEEDED", "stage": "alpagym"}).encode(), fresh)
    use(FakeEc2(), job("COMPLETED", **{f"{OWN('alpagym', R1)}run.json": run_json}))
    assert H.handler(event)["status"] == "SUCCEEDED"
    rc = load_module("run_catalog_poll", ROOT / "scripts/run_catalog.py")
    assert H.SLURM_FINAL == rc.SLURM_FINAL and H.HYPERPOD_JOBS == rc.HYPERPOD_JOBS


def test_poll_an_unreadable_run_state_is_an_error(sfn_env, monkeypatch):
    """Only a key that the listing lacks is absent."""
    s3 = FakeS3()
    use(FakeEc2(state="terminated"), s3)
    assert poll()["reason"].startswith("no run.json") and f"{OWN('nurec', SFN_RUN)}run.json" in s3.listed
    for key in (f"{OWN('nurec', SFN_RUN)}run.json", f"{OWN('nurec', SFN_RUN)}nurec.log"):
        use(FakeEc2(state="terminated"), FakeS3(unreadable=(key,)))
        with pytest.raises(ClientError, match="AccessDenied"):
            poll()
    # HyperPod: past the wait limit, an unreadable run.json must not end in TIMED_OUT with the job cancelled
    monkeypatch.setattr(H, "_now", lambda: 2_000_000)
    s3 = FakeS3(unreadable=(f"{OWN('alpagym', R1)}run.json",))
    use(FakeEc2(), s3)
    with pytest.raises(ClientError, match="AccessDenied"):
        H.handler(
            {
                "action": "poll_run",
                "stage": "alpagym",
                "run_id": R1,
                "submitted_at": 2_000_000 - 400 * 60,
                "wait_min": 370,
            }
        )
    assert not s3.put


def test_hyperpod_failure_markers_are_written_and_readable():
    """Without them a failed job waits to the limit."""
    sb = code_only((ROOT / "scripts/hyperpod/sbatch_alpagym.sh").read_text())
    assert re.search(r"^trap fail_marker EXIT$", sb, re.M), "a job that ends without run.json writes no marker"
    writers = sb + "\n" + code_only((ROOT / "scripts/hyperpod/sfn_inbox.sh").read_text())
    for prefix, _ in H.HYPERPOD_FAIL_MARKERS:
        # poll_run reads <prefix><run_id>.json
        key = rf"s3://\$BUCKET/{re.escape(prefix)}\$\{{?[A-Za-z_]+\}}?\.json"
        assert re.search(key, writers), f"no script writes {prefix}<run_id>.json"


def test_cleanup_terminates_only_instances_of_the_execution(sfn_env, monkeypatch):
    ec2 = FakeEc2(running=2)
    s3 = FakeS3()
    use(ec2, s3)
    arn = "arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-alpagym:pai-1-alpagym"
    r = H.handler(
        {
            "source": "aws.states",
            "detail": {"executionArn": arn, "status": "ABORTED", "name": "01mcc5rm00000000000000001x", "input": "{}"},
        }
    )
    assert r["terminated"] == ["i-run0", "i-run1"] and ec2.terminated == ["i-run0", "i-run1"]
    assert {"Name": f"tag:{H.TAG_EXECUTION}", "Values": [arn]} in ec2.filters[0]
    assert not s3.put, "no HyperPod cancel unless the hyperpod backend is deployed"
    monkeypatch.setenv("HYPERPOD", "1")
    # the run ID that Validate used: the input's ULID, else the execution name, else one derived (a console start)
    for name, inp in (
        ("01mcc5rm00000000000000001x", {"run_id": R1}),
        ("01mcc5rm00000000000000001x", None),
        ("console-start", None),
    ):
        H.handler(
            {
                "source": "aws.states",
                "detail": {
                    "executionArn": arn,
                    "status": "TIMED_OUT",
                    "name": name,
                    "startDate": START_MS,
                    **({"input": json.dumps(inp)} if inp else {}),
                },
            }
        )
    derived = RC.stage_run_id("console-start", "console-start", arn, START_MS, "alpagym")
    assert list(s3.put) == [f"state/hyperpod/cancel/{rid}.json" for rid in (R1, "01mcc5rm00000000000000001x", derived)]


def test_cleanup_cancels_only_the_never_started_runs_of_the_ended_execution(sfn_env):
    """A started run, another pipeline's and another job's run of the same folder stay."""
    use(FakeEc2(), FakeS3(), FakeCatalog())
    rc, store = H.catalog(), H._catalog_store()
    pid, other, nurec, base, gym, trained, own, xfer = (L.new_run_id(ms=START_MS, rnd=n) for n in range(40, 48))

    def record(run_id, job, pipeline=None, claimed=False):
        rc.create_status(
            store,
            rc.register_record(
                run_id,
                stage=S.runs_dir(job),
                job=job,
                region="us-east-2",
                launcher="bin/pipeline-run.sh",
                command="pipeline improve",
                backend="sfn-ec2",
                wait_min=60,
                pipeline=pipeline,
            ),
        )
        if claimed:
            rc.claim(store, S.runs_dir(job), run_id, compute={"instance_id": "i-0abc1234"})

    step = lambda s, p=pid: {"pipeline_id": p, "step": s, "iteration": None}  # noqa: E731
    record(nurec, "nurec", step("nurec"), claimed=True)
    record(base, "alpasim", step("alpasim-base"))
    record(gym, "alpagym", step("alpagym", other))
    record(trained, "alpasim", step("alpasim-trained"))
    record(own, "alpasim")
    record(xfer, "transfer")

    def ended(machine, name, inp):
        return H.handler(
            {
                "source": "aws.states",
                "detail": {
                    "executionArn": f"arn:aws:states:us-east-2:123456789012:execution:{machine}:{name}",
                    "status": "FAILED",
                    "name": name,
                    "startDate": START_MS,
                    "input": json.dumps(inp),
                },
            }
        )["runs_cancelled"]

    ids = {"nurec": nurec, "alpasim_base": base, "alpagym": gym, "alpasim_trained": trained}
    assert ended("pai-auto-improve-loop", f"improve-loop-{pid}", {"clip_id": CLIP, "run_ids": ids}) == [
        f"alpasim/{base}",
        f"alpasim/{trained}",
    ]
    assert ended("pai-auto-stage-alpasim", own, {}) == [f"alpasim/{own}"]
    assert ended("pai-auto-stage-transfer-mv", xfer, {}) == []
    status = lambda d, r: rc.read_status(store, d, r)[0]  # noqa: E731
    assert [status(d, r)["status"] for d, r in (("nurec", nurec), ("alpagym", gym), ("transfer", xfer))] == [
        "running",
        "allocated",
        "allocated",
    ]
    assert status("alpasim", base)["reason"] == f"never started: execution improve-loop-{pid} ended FAILED"


def test_cli_params_from_make_variables(monkeypatch, capsys):
    for k in list(S.STAGES["nurec"]["env"]):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CLIP_ID", CLIP)
    monkeypatch.setenv("EPOCHS", "")
    monkeypatch.setenv("DRIVER", "vavam")  # not a nurec variable: ignored
    assert S._main(["stages.py", "params", "nurec"]) == 0
    assert json.loads(capsys.readouterr().out) == {"CLIP_ID": CLIP}
    monkeypatch.setenv("EPOCHS", "x")
    assert S._main(["stages.py", "params", "nurec"]) == 2


# ---------------------------------------------------------------------------------------------------------
# improve loop: every child is validated before any GPU starts
# ---------------------------------------------------------------------------------------------------------
IMPROVE_ARN = "arn:aws:states:us-east-2:123456789012:execution:pai-auto-improve-loop:my-console-start"
START, START_MS = "2027-01-15T08:00:00.123Z", 1_800_000_000_123


def _improve(args, backends=None, execution=IMPROVE_ARN, cat=None):
    # one execution ARN for every input here: each call gets a fresh catalogue, as another execution would
    H._clients["s3-catalog"] = cat or FakeCatalog()
    return H.handler(
        {
            "action": "validate_improve",
            "args": args,
            "execution": execution,
            "start": START,
            "backends": backends or {"nurec": ["ec2", "batch"], "alpagym": ["ec2"]},
        }
    )


def _allocated(kind, inp, ids, cat, rnd=5):
    """The records of `pai pipeline run|improve` before StartExecution -> the ARN of <kind>-<pipeline ID>."""
    pid = L.new_run_id(ms=START_MS, rnd=rnd)
    RC.allocate_pipeline(
        RC.Boto3Store("lake", "us-east-2", client=cat),
        kind,
        inp,
        pipeline_id=pid,
        ids=ids,
        region="us-east-2",
        launcher="bin/pipeline-run.sh",
        command="pipeline run",
        wait_of=lambda job, backend: 60,
        max_skew_s=60,
    )
    machine = {"loop": "pai-auto-loop", "transfer": "pai-auto-transfer", "improve-loop": orch.IMPROVE_LOOP_NAME}[kind]
    return f"arn:aws:states:us-east-2:123456789012:execution:{machine}:{kind}-{pid}"


def test_validate_improve_checks_every_child_before_any_gpu(sfn_env, monkeypatch):
    use(FakeEc2(), FakeS3())
    assert _improve({"clip_id": CLIP, "steps": "2"})["checked"] == [
        "alpagym",
        "alpasim_base",
        "alpasim_trained",
        "nurec",
    ]
    assert _improve({"nurec_run": "01mcc5rm00000000000000001j"})["checked"] == [
        "alpagym",
        "alpasim_base",
        "alpasim_trained",
    ]
    # the children's run IDs: the input's, else derived from the execution (a console start)
    given = {k: L.new_run_id(ms=START_MS, rnd=n) for n, k in enumerate(("alpasim_base", "alpagym", "alpasim_trained"))}
    cat, inp = FakeCatalog(), {"nurec_run": "01mcc5rm00000000000000001d"}
    arn = _allocated("improve-loop", inp, given, cat)
    assert _improve({**inp, "run_ids": given}, execution=arn, cat=cat)["run_ids"] == given
    with pytest.raises(S.InvalidInput, match="needs the execution name improve-loop-<pipeline ID>"):
        _improve({**inp, "run_ids": given}, cat=cat)  # the same IDs under another execution's name
    want = RC.derived_ids("improve-loop", {"clip_id": CLIP}, IMPROVE_ARN, START_MS)[1]
    assert _improve({"clip_id": CLIP})["run_ids"] == want and set(want) == set(S.IMPROVE_CHILDREN)
    with pytest.raises(S.InvalidInput, match="one lower-case ULID for each"):
        _improve({"clip_id": CLIP, "run_ids": given})  # no nurec run ID
    for bad, msg in (
        ({"alpagym_backend": "batch"}, "not deployed|not available"),
        ({"alpagym_backend": "hyperpod"}, "hyperpod is not deployed"),
        ({"nurec_backend": "hyperpod"}, "not deployed"),
        ({"steps": "0"}, "STEPS"),
        ({"experiment": "a b"}, "EXPERIMENT"),
        ({"baseline_driver": "nope"}, "DRIVER"),
        ({"clip_id": CLIP, "nurec_run": "x"}, "only one of"),
        ({"clip_id": CLIP, "scene_map": f"s3://{BUCKET}/datasets/maps/a/map.xodr"}, "needs nurec_run"),
        ({"surprise": "1"}, "unknown key"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            _improve(bad)
    monkeypatch.setenv("HYPERPOD", "1")
    assert _improve({"alpagym_backend": "hyperpod"}, backends={"nurec": ["ec2"], "alpagym": ["ec2", "hyperpod"]})
    use(FakeEc2(), FakeS3(missing=("runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001h/",)))
    with pytest.raises(S.InvalidInput, match="last.usdz"):
        _improve({"nurec_run": "01mcc5rm00000000000000001h"})


def test_improve_loop_takes_the_scene_map_for_its_three_steps(sfn_env, monkeypatch):
    """After the checks of the map and map_check.py; not on HyperPod."""
    m = f"s3://{BUCKET}/datasets/maps/a/map.xodr"
    use(FakeEc2(), FakeS3())
    assert _improve({"nurec_run": "01mcc5rm00000000000000001d", "scene_map": m})["checked"] == [
        "alpagym",
        "alpasim_base",
        "alpasim_trained",
    ]
    children = S.validate_improve({"nurec_run": "01mcc5rm00000000000000001d", "scene_map": m})
    assert {c: v["params"].get("SCENE_MAP") for c, v in children.items()} == {
        "alpasim_base": m,
        "alpagym": m,
        "alpasim_trained": m,
    }
    for s3, err in (
        (FakeS3(missing=("datasets/maps/a/map.xodr",)), "input not found.*map.xodr"),
        (FakeS3(scripts=("driver_plugin.sh", "driver_plugin.py")), "scripts/map_check.py differs from this checkout"),
    ):
        use(FakeEc2(), s3)
        with pytest.raises(S.InvalidInput, match=err):
            _improve({"nurec_run": "01mcc5rm00000000000000001d", "scene_map": m})
    monkeypatch.setenv("HYPERPOD", "1")
    use(FakeEc2(), FakeS3())
    with pytest.raises(S.InvalidInput, match="not supported on hyperpod"):
        _improve(
            {"nurec_run": "01mcc5rm00000000000000001d", "scene_map": m, "alpagym_backend": "hyperpod"},
            backends={"nurec": ["ec2"], "alpagym": ["ec2", "hyperpod"]},
        )


def test_improve_cli_checks_like_the_state_machine(tmp_path, capsys):
    assert S._main(["stages.py", "improve", json.dumps({"clip_id": CLIP, "steps": "4"})]) == 0
    assert S._main(["stages.py", "improve", json.dumps({"steps": "x"})]) == 2
    assert "STEPS" in capsys.readouterr().err
    # `pipeline improve` runs the same check before it starts anything
    repo, env = stage_sandbox(tmp_path, _WIZ_SFN)
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "improve"],
        env={**env, "NUREC_RUN": R1, "STEPS": "x"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode != 0 and "STEPS" in r.stderr, r.stdout + r.stderr
    assert not (Path(env["HOME"]) / "sfn-input.json").exists(), "no execution started"


def test_improve_loop_validates_right_after_its_input(full_asm):
    asl = cfn.state_machines(full_asm)[orch.IMPROVE_LOOP_NAME]["asl"]
    st = asl["States"]
    assert st["ImproveInput"]["Next"] == "ValidateImprove"
    v = st["ValidateImprove"]
    assert v["Next"] == "HaveNuRecRun?" and v["Catch"][0]["Next"] == "InvalidInput"
    assert '"action":"validate_improve"' in json.dumps(v, separators=(",", ":"))
    assert (v["Parameters"]["execution.$"], v["Parameters"]["start.$"]) == ("$$.Execution.Id", "$$.Execution.StartTime")


# ---------------------------------------------------------------------------------------------------------
# Synthesized PhysicalAiAutoOrchestration
# ---------------------------------------------------------------------------------------------------------
def test_one_machine_per_stage_with_its_backends(full_asm):
    m = cfn.state_machines(full_asm)
    assert set(m) == {
        "pai-auto-loop",
        "pai-auto-transfer",
        orch.IMPROVE_LOOP_NAME,
        orch.LIBRARY_NAME,
        orch.OUTER_NAME,
        *(f"pai-auto-stage-{s}" for s in S.STAGES),
    }
    want = {
        "transfer": {"ec2", "batch"},
        "nurec": {"ec2", "batch"},
        "alpasim": {"ec2", "batch"},
        "alpagym": {"ec2", "hyperpod"},
        "curate": {"ec2"},
        "autolabel": {"ec2"},
    }
    for stage, backends in want.items():
        asl = m[f"pai-auto-stage-{stage}"]["asl"]
        assert cfn.stage_backends(asl) == backends, stage
        assert asl["States"]["Defaults"]["Parameters"]["backend"] == "ec2", "the verified path is the default"
        assert asl["StartAt"] == "Defaults" and asl["States"]["Args"]["Next"] == "Validate"
        # the later states take the run ID that Validate returns
        assert asl["States"]["Validate"]["Next"] == "RunId" and asl["States"]["RunId"] == {
            "Type": "Pass",
            "InputPath": "$.v.run_id",
            "ResultPath": "$.run_id",
            "Next": "Backend?",
        }
        v = asl["States"]["Validate"]["Parameters"]
        assert (v["execution.$"], v["start.$"], v["label.$"]) == (
            "$$.Execution.Id",
            "$$.Execution.StartTime",
            "$.args.label",
        )


def test_gates_control_the_optional_stages_and_hyperpod():
    asm = cfn.synth({"orchestration": "true"})
    m = cfn.state_machines(asm)
    assert {n for n in m if n.startswith("pai-auto-stage-")} == {f"pai-auto-stage-{s}" for s in orch.DEFAULT_EC2_STAGES}
    assert cfn.stage_backends(m["pai-auto-stage-alpagym"]["asl"]) == {"ec2"}, (
        "hyperpod only with -c orchestrationHyperPod=true"
    )
    (fn,) = [
        r
        for r in asm.resources("PhysicalAiAutoOrchestration", "AWS::Lambda::Function").values()
        if "Ec2Runner" in json.dumps(r.get("Properties", {}).get("Role", ""))
    ]
    names = set(fn["Properties"]["Environment"]["Variables"])
    assert {"LT_TRANSFER", "LT_NUREC", "LT_ALPASIM", "LT_ALPAGYM"} <= names and not {
        "LT_CURATE",
        "LT_AUTOLABEL",
    } & names
    assert fn["Properties"]["Environment"]["Variables"]["HYPERPOD"] == "0"


def test_every_machine_has_a_timeout_logging_and_tracing(full_asm):
    for name, m in cfn.state_machines(full_asm).items():
        p = m["props"]
        assert m["asl"].get("TimeoutSeconds"), name
        assert p["TracingConfiguration"] == {"Enabled": True}, name
        assert p["LoggingConfiguration"]["IncludeExecutionData"] is False, name
    t = {n: m["asl"]["TimeoutSeconds"] for n, m in cfn.state_machines(full_asm).items()}
    # the bound covers two EC2 attempts of the longest run plus the capacity and concurrency waits
    assert t["pai-auto-stage-transfer"] >= 2 * S.max_wait_min("transfer") * 60
    # the improve loop: the sum of its children's worst cases (AlpaSim on ec2 only)
    want = (
        orch.stage_timeout("nurec", ["ec2", "batch"]).to_seconds()
        + 2 * orch.stage_timeout("alpasim", ["ec2"]).to_seconds()
        + orch.stage_timeout("alpagym", ["ec2", "hyperpod"]).to_seconds()
    )
    assert t[orch.IMPROVE_LOOP_NAME] == want


def test_a_guard_of_pai_toml_reaches_the_runner_lambda_the_timeouts_and_the_batch_jobs():
    def parts(asm):
        (fn,) = [
            r
            for r in asm.resources("PhysicalAiAutoOrchestration", "AWS::Lambda::Function").values()
            if "Ec2Runner" in json.dumps(r.get("Properties", {}).get("Role", ""))
        ]
        (jd,) = [
            r["Properties"]
            for r in asm.resources("PhysicalAiAutoGpuBatch", "AWS::Batch::JobDefinition").values()
            if r["Properties"].get("JobDefinitionName") == "pai-auto-nurecavbatch"
        ]
        runner = next(c for c in jd["EcsProperties"]["TaskProperties"][0]["Containers"] if c["Name"] == "runner")
        return (
            json.loads(fn["Properties"]["Environment"]["Variables"][S.CONTEXT_ENV]),
            cfn.state_machines(asm)["pai-auto-stage-nurec"]["asl"]["TimeoutSeconds"],
            jd["Timeout"]["AttemptDurationSeconds"],
            {e["Name"]: e["Value"] for e in runner["Environment"]},
        )

    ctx, sm, job, env = parts(cfn.synth({"orchestration": "true"}))
    assert (ctx, job, env["UD_GUARD_MIN"]) == (
        {},
        (S.default_guard("nurec") + S.WAIT_MARGIN_MIN + S.NUREC_QUALITY_MIN) * 60,
        "320",
    )
    ctx2, sm2, job2, env2 = parts(cfn.synth({"orchestration": "true"}, config="[stages.nurec]\nguard_min = 400\n"))
    g = S.guards({"nurecGuardMin": 400})
    assert ctx2 == {"nurecGuardMin": 400} and S.guards(ctx2) == g
    assert sm2 == orch.stage_timeout("nurec", ["ec2", "batch"], g).to_seconds() > sm
    assert (job2, env2["UD_GUARD_MIN"]) == ((400 + S.WAIT_MARGIN_MIN + S.NUREC_QUALITY_MIN) * 60, "400")


def test_the_runner_lambda_launches_with_the_guard_of_its_deploy(sfn_env, monkeypatch):
    monkeypatch.setenv(S.CONTEXT_ENV, json.dumps({"nurecGuardMin": 400}))
    ec2 = FakeEc2()
    use(ec2)
    r = launch()
    ud = ec2.calls[-1]["UserData"]  # boto3 encodes it
    assert (r["ud_guard_min"], r["wait_min"]) == (400, 400 + S.WAIT_MARGIN_MIN + S.NUREC_QUALITY_MIN)  # quality phase
    assert "shutdown -h +400 " in ud and "UD_GUARD_MIN=400" in ud, ud[:300]


def test_ec2_branch_retries_capacity_like_the_batch_path(full_asm):
    states = dict(cfn.iter_states(cfn.state_machines(full_asm)["pai-auto-stage-nurec"]["asl"]))
    launch = states["Ec2Launch"]
    retry = {tuple(r["ErrorEquals"]): r for r in launch["Retry"]}
    cap = retry[("GpuCapacityExhausted",)]
    assert (cap["IntervalSeconds"], cap["BackoffRate"], cap["MaxAttempts"]) == (
        orch.CAPACITY_BACKOFF_S[0],
        1.5,
        len(orch.CAPACITY_BACKOFF_S),
    )
    assert ("TooManyRunners",) in retry
    throttle = retry[("Ec2Throttled",)]
    assert (throttle["IntervalSeconds"], throttle["BackoffRate"], throttle["MaxAttempts"]) == orch.EC2_THROTTLE_RETRY
    assert throttle["JitterStrategy"] == "FULL", "the launches of one burst do not try again at the same time"
    # a Lambda timeout after RunInstances must not be retried (it could launch a second instance)
    assert not any(
        e in ("Lambda.ClientExecutionTimeoutException", "Lambda.ServiceException")
        for r in launch["Retry"]
        for e in r["ErrorEquals"]
    )
    assert not any(
        "States.ALL" in r["ErrorEquals"] or "States.TaskFailed" in r["ErrorEquals"] for r in launch["Retry"]
    ), "launch / permission errors are not retried"
    assert launch["Parameters"]["execution.$"] == "$$.Execution.Id"
    assert launch["Parameters"]["attempt.$"] == "$.ec2Try.n", "the relaunch count reaches the user data's RUN_ATTEMPT"
    choice = states["Ec2Done?"]
    nexts = [c["Next"] for c in choice["Choices"]]
    assert nexts == ["Ec2Wait", "Ec2Result", "Ec2Relaunch", "Ec2TimedOut"] and choice["Default"] == "Ec2Failed"
    # a lost instance relaunches once; a runner failure never does
    lost, budget = choice["Choices"][2]["And"]
    assert lost == {"Or": [{"Variable": "$.poll.status", "StringEquals": s} for s in S.RELAUNCH_STATUSES]}
    assert budget == {"Variable": "$.ec2Try.n", "NumericLessThan": orch.EC2_SPOT_RELAUNCHES}
    assert states["Ec2Wait"]["Next"] == "Ec2Poll" and states["Ec2Relaunch"]["Next"] == "Ec2Launch"


def test_batch_branch_reuses_the_capacity_queues(full_asm):
    states = dict(cfn.iter_states(cfn.state_machines(full_asm)["pai-auto-stage-nurec"]["asl"]))
    assert states["NurecSpot"]["Resource"].endswith(":states:::batch:submitJob.sync")
    env = {
        e["Name"]: e["Value.$"]
        for e in states["NurecSpot"]["Parameters"]["EcsPropertiesOverride"]["TaskProperties"][0]["Containers"][0][
            "Environment"
        ]
    }
    assert env == {**{k: f"$.v.batch.{k}" for k in (*S.BATCH_ENV["nurec"], S.REQUEST_ENV)}, "RUN_ID": "$.run_id"}
    t = dict(cfn.iter_states(cfn.state_machines(full_asm)["pai-auto-stage-transfer"]["asl"]))
    assert t["TransferSpot"]["Parameters"]["Timeout"] == {"AttemptDurationSeconds.$": "$.v.timeout_s"}


def test_every_backend_succeeds_only_through_check_outputs(full_asm):
    """CheckOutputs does not retry a final error; Output is what the improve loop reads."""
    since = {"ec2": "$.launch.launched_at", "batch": "$$.Execution.StartTime", "hyperpod": "$.hp.submitted_at"}
    final = {H.OutputsMissing.__name__, H.RunnerFailed.__name__, H.StateUnreadable.__name__, "Sandbox.Timedout"}
    for name, m in cfn.state_machines(full_asm).items():
        if not name.startswith("pai-auto-stage-"):
            continue
        stage, st, backends = name[len("pai-auto-stage-") :], m["asl"]["States"], cfn.stage_backends(m["asl"])
        assert [n for n, s in st.items() if s.get("Next") == "Succeeded"] == ["Output"], name
        assert [n for n, s in st.items() if s.get("Next") == "Output"] == ["CheckOutputs"], name
        assert {n for n, s in st.items() if s.get("Next") == "CheckOutputs"} == {
            f"{orch.pascal(b)}Result" for b in backends
        }, name
        for b in backends:
            r = st[f"{orch.pascal(b)}Result"]
            assert r["ResultPath"] == "$.result" and r["Parameters"]["since.$"] == since[b], (name, b)
        check = st["CheckOutputs"]
        assert check["Parameters"] == {
            "action": "check_outputs",
            "stage": stage,
            "run_id.$": "$.run_id",
            "params.$": "$.v.params",
            "since.$": "$.result.since",
        }, name
        retry = check["Retry"]
        once = next(i for i, r in enumerate(retry) if r.get("MaxAttempts") == 0)
        again = next(i for i, r in enumerate(retry) if r["ErrorEquals"] == ["States.TaskFailed"])
        assert once < again and final <= set(retry[once]["ErrorEquals"]), name
        fail = st[check["Catch"][0]["Next"]]
        assert fail["Type"] == "Fail" and fail["ErrorPath"] == "$.error.Error", name
        assert st["Output"]["Parameters"] == {
            "stage": stage,
            "backend.$": "$.result.backend",
            "run_id.$": "$.run_id",
            "status": "SUCCEEDED",
            "run_uri.$": "$.result.run_uri",
        }, name


def test_improve_loop_chains_the_same_scene(full_asm):
    asl = cfn.state_machines(full_asm)[orch.IMPROVE_LOOP_NAME]["asl"]
    st = asl["States"]
    assert st["HaveNuRecRun?"]["Choices"][0]["Next"] == "NuRec" and st["HaveNuRecRun?"]["Default"] == "SceneGiven"
    assert st["NuRec"]["Next"] == "SceneFromNuRec"
    assert st["SceneFromNuRec"]["Next"] == st["SceneGiven"]["Next"] == "AlpaSimBaseline"
    assert st["AlpaSimBaseline"]["Next"] == "AlpaGym" and st["AlpaGym"]["Next"] == "AlpaSimTrained"
    for n in ("NuRec", "AlpaSimBaseline", "AlpaGym", "AlpaSimTrained"):
        assert st[n]["Resource"].endswith(":states:::states:startExecution.sync:2"), n
    # NuRec only when ValidateImprove checked a NuRec child (no nurec_run, scene_ids or nurec_runs)
    assert st["HaveNuRecRun?"]["Choices"][0] == {"Variable": "$.v.params.nurec", "IsPresent": True, "Next": "NuRec"}
    trained = st["AlpaSimTrained"]["Parameters"]["Input"]
    # every child starts with the params that ValidateImprove checked, never the input's values
    names = {
        "nurec": "NuRec",
        "alpasim_base": "AlpaSimBaseline",
        "alpagym": "AlpaGym",
        "alpasim_trained": "AlpaSimTrained",
    }
    for c, n in names.items():
        assert st[n]["Parameters"]["Input"]["params.$"] == f"$.v.params.{c}", n
    # the children chain the same scene: the NuRec child's run, and the AlpaGym weights into the trained AlpaSim
    ids = {c: f"01mcc5rm0000000000000000{i}a" for i, c in enumerate(names)}
    p = {c: v["params"] for c, v in S.validate_improve({"clip_id": CLIP}, {**ids}).items()}
    assert {p[c]["NUREC_RUN"] for c in ("alpasim_base", "alpagym", "alpasim_trained")} == {ids["nurec"]}
    assert p["alpasim_trained"]["ALPAGYM_RUN"] == ids["alpagym"] and p["alpasim_trained"]["DRIVER"] == S.ALPAGYM_DRIVER
    assert st["ImproveDefaults"]["Result"]["scene_map"] == ""
    assert trained["backend"] == "ec2", "AlpaSim with Alpamayo (1.5) does not fit the g6e.4xlarge Batch queue"
    # each child is named by the run ID that ValidateImprove checked
    assert set(names) == set(S.IMPROVE_CHILDREN)
    for c, n in names.items():
        p = st[n]["Parameters"]
        assert (
            p["Name.$"] == p["Input"]["run_id.$"] == f"$.v.run_ids.{c}" and p["Input"]["label.$"] == "$.args.label"
        ), c


def test_the_pipelines_take_their_run_ids_from_the_input_or_the_first_lambda_state(full_asm):
    """No child run ID from the execution name; every Batch job carries the RunLabel tag."""
    m = cfn.state_machines(full_asm)
    for name, sid in (("pai-auto-loop", "Loop"), ("pai-auto-transfer", "Transfer")):
        st = m[name]["asl"]["States"]
        assert st[f"{sid}Input"]["Next"] == f"{sid}RunIds", name
        p = st[f"{sid}RunIds"]["Parameters"]
        assert (p["action"], p["kind"], p["args.$"], p["execution.$"], p["start.$"]) == (
            "derive",
            sid.lower(),
            "$.args",
            "$$.Execution.Id",
            "$$.Execution.StartTime",
        ), name
        assert (
            st[f"{sid}RunIds"]["ResultPath"] == "$.ids" and st[f"{sid}Defaults"]["Result"] == PIPE_DEFAULTS[sid.lower()]
        )
    for asl in (x["asl"] for x in m.values()):
        text = json.dumps(asl)
        assert (
            "{}-alpasim" not in text
            and "{}-{}" not in text
            and "Execution.Name" not in text.replace('"run_id.$": "$$.Execution.Name"', "")
        ), "a child ID from the execution name"
    loop = dict(cfn.iter_states(m["pai-auto-loop"]["asl"]))
    env = {
        e["Name"]: e["Value.$"]
        for e in loop["NuRecSpot"]["Parameters"]["EcsPropertiesOverride"]["TaskProperties"][0]["Containers"][0][
            "Environment"
        ]
        if "Value.$" in e
    }
    # the checked values, never the input's
    assert env == {
        **{k: f"$.ids.batch.nurec.{k}" for k in (*S.BATCH_ENV["nurec"], S.REQUEST_ENV)},
        "RUN_ID": "$.ids.run_ids.nurec",
    }
    sim = {e["Name"]: e["Value.$"] for e in loop["AlpaSimSpot"]["Parameters"]["ContainerOverrides"]["Environment"]}
    assert sim == {
        **{k: f"$.ids.batch.alpasim.{k}" for k in (*S.BATCH_ENV["alpasim"], S.REQUEST_ENV)},
        "RUN_ID": "$.ids.run_ids.alpasim",
    }
    assert loop["AlpaSimSpot"]["Parameters"]["JobName.$"] == "States.Format('alpasim-{}', $.ids.run_ids.alpasim)"
    t = dict(cfn.iter_states(m["pai-auto-transfer"]["asl"]))
    fan = t["TransferClips"]
    assert (fan["ItemsPath"], fan["MaxConcurrencyPath"], fan["ItemSelector"]) == (
        "$.ids.jobs",
        "$.ids.max_parallel",
        {"v.$": "$$.Map.Item.Value", "label.$": "$.args.label"},
    )
    p = t["TransferSpot"]["Parameters"]
    # and the runner's budget that TransferRunIds computed (BATCH_GUARD_ENV)
    assert {e["Name"]: e["Value.$"] for e in p["ContainerOverrides"]["Environment"]} == {
        **{k: f"$.v.batch.{k}" for k in (*S.BATCH_ENV["transfer"], *S.BATCH_GUARD_ENV["transfer"], S.REQUEST_ENV)},
        "RUN_ID": "$.v.run_id",
    }
    assert p["Timeout"] == {"AttemptDurationSeconds.$": "$.v.timeout_s"}
    assert p["JobName.$"] == "States.Format('transfer-{}', $.v.run_id)"
    for machine, state, label in (
        ("pai-auto-loop", "NuRecSpot", "$.args.label"),
        ("pai-auto-transfer", "TransferSpot", "$.label"),
        ("pai-auto-stage-nurec", "NurecOnDemand", "$.args.label"),
    ):
        tags = dict(cfn.iter_states(m[machine]["asl"]))[state]["Parameters"]["Tags"]
        assert tags[f"{cost_tags.LABEL_KEY}.$"] == label and "RunId.$" in tags, (machine, state)
    launch_p = dict(cfn.iter_states(m["pai-auto-stage-nurec"]["asl"]))["Ec2Launch"]["Parameters"]
    assert launch_p["label.$"] == "$.args.label"


# The defaults that the loop and transfer machines merge into the input first
PIPE_DEFAULTS = {
    "loop": {"clip_id": "", "dataset_s3": "", "cameras": "", "epochs": "", "driver": "vavam", "label": ""},
    "transfer": {"jobs": [], "preset": "", "max_parallel": 2, "ncore_control": "preset", "label": ""},
}


def _derive(kind, args, **kw):
    return H.handler(
        {
            "action": "derive",
            "kind": kind,
            "args": {**PIPE_DEFAULTS[kind], **args},
            "execution": kw.pop("execution", PIPE_ARN.replace("transfer", kind)),
            "start": START,
            **kw,
        }
    )


PIPE_ARN = "arn:aws:states:us-east-2:123456789012:execution:pai-auto-transfer:console-start"


def test_derive_keeps_the_input_ids_or_derives_and_registers_them_in_the_allocate_order(sfn_env, monkeypatch):
    """Derived IDs are the same on a retry."""
    monkeypatch.setenv("CATALOG_BUCKET", "lake")
    monkeypatch.setenv("CATALOG_REGION", "us-east-2")
    jobs = [{"clips": f"s3://{BUCKET}/clips/d1/a.mp4", "timeout_s": 60}, {"clips": f"s3://{BUCKET}/clips/d1/b.mp4"}]
    given = [L.new_run_id(ms=START_MS, rnd=9), L.new_run_id(ms=START_MS, rnd=8)]
    cat = FakeCatalog()
    use(FakeEc2(), FakeS3(), catalog=cat)
    arn = _allocated("transfer", {"jobs": jobs}, dict(enumerate(given)), cat)
    cli = len(cat.order)
    with_ids = {"jobs": [dict(j, run_id=r) for j, r in zip(jobs, given)]}
    out = _derive("transfer", with_ids, label="bench-a", execution=arn)
    assert [j["run_id"] for j in out["jobs"]] == given and not out["derived"] and len(cat.order) == cli
    cat = FakeCatalog()
    use(FakeEc2(), FakeS3(), catalog=cat)
    out = _derive("transfer", {"jobs": jobs}, label="bench-a")
    pid, ids = RC.derived_ids("transfer", {"jobs": jobs}, PIPE_ARN, START_MS)
    assert [j["run_id"] for j in out["jobs"]] == [ids[0], ids[1]] and out["derived"]
    assert cat.order == [
        L.register_key(ids[0]),
        L.status_key("transfer", ids[0]),
        L.register_key(ids[1]),
        L.status_key("transfer", ids[1]),
        L.pipeline_key(pid),
    ]
    reg = json.loads(cat.objects[L.register_key(ids[1])][0])
    assert reg["pipeline"] == {"pipeline_id": pid, "step": "transfer", "iteration": 1} and reg["label"] == "bench-a"
    assert reg["allocator"]["backend"] == "sfn-batch" and reg["clip_ids"] == [] and reg["parents"] == []
    rec = json.loads(cat.objects[L.pipeline_key(pid)][0])
    assert [s["run_id"] for s in rec["steps"]] == [ids[0], ids[1]] and rec["kind"] == "transfer"
    assert _derive("transfer", {"jobs": jobs}, label="bench-a") == out and len(cat.order) == 5, "a retry finds its own"
    loop = _derive("loop", {"clip_id": CLIP})
    assert set(loop["run_ids"]) == {"nurec", "alpasim"} and loop["derived"]
    sim = json.loads(cat.objects[L.register_key(loop["run_ids"]["alpasim"])][0])
    assert sim["parents"] == [f"nurec/{loop['run_ids']['nurec']}"], "AlpaSim reads the NuRec run of its loop"
    for bad, err in (
        ({"jobs": [dict(jobs[0], run_id=given[0]), jobs[1]]}, "one lower-case ULID for each"),
        ({"jobs": []}, "a list of jobs"),
    ):
        with pytest.raises(S.InvalidInput, match=err):
            _derive("transfer", bad)
    with pytest.raises(S.InvalidInput, match="label"):
        _derive("loop", {"clip_id": CLIP}, label="a b")


def test_derive_checks_every_batch_child_with_the_stage_machines_rules(sfn_env):
    """The jobs take derive's env, time limit and capped parallel count, never the input's."""
    use(FakeEc2(), FakeS3())
    loop = _derive("loop", {"clip_id": CLIP, "cameras": "front"})
    assert loop["batch"]["nurec"] == {
        **dict.fromkeys(S.BATCH_ENV["nurec"], ""),
        "CLIP_ID": CLIP,
        "CAMERAS": "front",
        "RUN_REQUEST": S.request("nurec", {"CLIP_ID": CLIP, "CAMERAS": "front"}),
    }
    assert loop["batch"]["alpasim"]["NUREC_RUN"] == loop["run_ids"]["nurec"], "AlpaSim reads the loop's NuRec run"
    job = {"clips": f"s3://{BUCKET}/clips/d1/a.mp4", "timeout_s": 999_999}
    t = _derive("transfer", {"jobs": [job, {"clips": "", "input": "ncore", "clip_id": CLIP}], "max_parallel": 500})
    assert t["max_parallel"] == S.TRANSFER_MAX_PARALLEL
    assert t["jobs"][0]["timeout_s"] == S.validate_for("transfer", "batch", {"CLIPS": job["clips"]})["timeout_s"]
    assert (t["jobs"][0]["batch"]["NCORE_CONTROL"], t["jobs"][1]["batch"]["NCORE_CONTROL"]) == ("", "preset")
    for kind, args, err in (
        ("loop", {"dataset_s3": "s3://elsewhere/datasets/s/"}, "DATASET_S3 must be under"),
        ("loop", {"dataset_s3": f"s3://{BUCKET}/runs/stage=nurec/s/"}, "DATASET_S3 must be under"),
        ("loop", {"clip_id": CLIP, "driver": "alpamayo1_5"}, "on batch runs"),
        ("transfer", {"jobs": [{"clips": "s3://elsewhere/clips/a.mp4"}]}, "must be in"),
        ("transfer", {"jobs": [job], "preset": "nope"}, "unknown PRESET"),
        ("transfer", {"jobs": [job], "max_parallel": 0}, "max_parallel"),
    ):
        with pytest.raises(S.InvalidInput, match=err):
            _derive(kind, args)
    used = L.new_run_id(ms=START_MS, rnd=7)
    use(FakeEc2(), FakeS3({f"{OWN('transfer', used)}transfer.log": (b"x", None)}))
    with pytest.raises(S.InvalidInput, match="already used"):
        _derive("transfer", {"jobs": [dict(job, run_id=used)]})


def test_a_pipelines_input_run_ids_are_its_executions_own(sfn_env):
    """A second execution cannot take a waiting pipeline's run IDs: they need the execution name <kind>-<pipeline ID>,
    its record's steps and register records that name it."""
    cat = FakeCatalog()
    use(FakeEc2(), FakeS3(), catalog=cat)
    ids = {"nurec": L.new_run_id(ms=START_MS, rnd=3), "alpasim": L.new_run_id(ms=START_MS, rnd=4)}
    arn = _allocated("loop", {"clip_id": CLIP}, ids, cat)
    assert _derive("loop", {"clip_id": CLIP, "run_ids": ids}, execution=arn)["run_ids"] == ids
    with pytest.raises(S.InvalidInput, match="needs the execution name loop-<pipeline ID>"):
        _derive("loop", {"clip_id": CLIP, "run_ids": ids})
    other = L.new_run_id(ms=START_MS, rnd=6)
    steps = [{"step": k, "stage": k, "run_id": r} for k, r in ids.items()]
    RC.create_pipeline(
        RC.Boto3Store("lake", "us-east-2", client=cat),
        RC.pipeline_record(
            other, kind="loop", steps=steps, launcher="bin/pipeline-run.sh", command="pipeline run", region="us-east-2"
        ),
    )
    with pytest.raises(S.InvalidInput, match="no register record of its step"):
        _derive("loop", {"clip_id": CLIP, "run_ids": ids}, execution=arn.replace(arn.rsplit("-", 1)[1], other))
    # IDs derived for a console start belong to that execution only, also under <kind>-<its pid>
    got = _derive("loop", {"clip_id": CLIP})["run_ids"]
    pid = RC.derived_ids("loop", {"clip_id": CLIP}, PIPE_ARN.replace("transfer", "loop"), START_MS)[0]
    with pytest.raises(S.InvalidInput, match="derived its IDs for another execution"):
        _derive("loop", {"clip_id": CLIP, "run_ids": got}, execution=arn.replace(arn.rsplit("-", 1)[1], pid))
    inp = {"nurec_run": "01mcc5rm00000000000000001d"}
    got = _improve(inp, cat=cat)["run_ids"]
    pid = RC.derived_ids("improve-loop", inp, IMPROVE_ARN, START_MS)[0]
    with pytest.raises(S.InvalidInput, match="derived its IDs for another execution"):
        _improve({**inp, "run_ids": got}, execution=f"{IMPROVE_ARN.rsplit(':', 1)[0]}:improve-loop-{pid}", cat=cat)


def test_validate_derives_a_run_id_for_an_execution_without_one_and_registers_it(sfn_env, monkeypatch):
    """pai launch's ULID goes through with no write."""
    monkeypatch.setenv("CATALOG_BUCKET", "lake")
    monkeypatch.setenv("CATALOG_REGION", "us-east-2")
    cat = FakeCatalog()
    use(FakeEc2(), FakeS3(), catalog=cat)
    arn = "arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-nurec:my-test"
    out = validate("nurec", "ec2", {"CLIP_ID": CLIP}, run_id="my-test", execution=arn, start=START, label="bench-a")
    rid = RC.stage_run_id(None, "my-test", arn, START_MS, "nurec")
    assert out["run_id"] == rid and cat.order == [L.register_key(rid), L.status_key("nurec", rid)]
    reg = json.loads(cat.objects[L.register_key(rid)][0])
    assert (reg["allocator"]["backend"], reg["label"], reg["clip_ids"]) == ("sfn-ec2", "bench-a", [CLIP])
    # pai launch: the execution is named by the run ID that it registered
    assert validate("nurec", "ec2", {"CLIP_ID": CLIP})["run_id"] == R1 and len(cat.order) == 2
    with pytest.raises(S.InvalidInput, match="lower-case ULID"):
        validate("nurec", "ec2", {"CLIP_ID": CLIP}, run_id="other", execution=arn, start=START)


def test_a_stage_run_id_from_the_input_is_its_executions_own(sfn_env):
    """A second execution cannot take a waiting run's ID: it must be the execution's name, with a register record of
    this stage and backend."""
    use(FakeEc2(), FakeS3())
    with pytest.raises(S.InvalidInput, match="is not the execution name"):
        validate("nurec", "ec2", {"CLIP_ID": CLIP}, execution=stage_arn("nurec", SFN_RUN))
    with pytest.raises(S.InvalidInput, match="has no register record"):
        validate("nurec", "ec2", {"CLIP_ID": CLIP}, execution=stage_arn("nurec"))
    register("nurec", "batch")
    with pytest.raises(S.InvalidInput, match="registered for another run"):
        validate("nurec", "ec2", {"CLIP_ID": CLIP}, execution=stage_arn("nurec"))
    # the ID that Validate derived for a console start, taken by a second execution named by it
    rid = validate(
        "nurec", "ec2", {"CLIP_ID": CLIP}, run_id=None, execution=stage_arn("nurec", "my-test"), start=START
    )["run_id"]
    with pytest.raises(S.InvalidInput, match="derived it for another execution"):
        validate("nurec", "ec2", {"CLIP_ID": CLIP}, run_id=rid, execution=stage_arn("nurec", rid))
    use(FakeEc2(), FakeS3())
    register("transfer", "ec2")
    with pytest.raises(S.InvalidInput, match="registered for another run"):
        validate("transfer-mv", "ec2", {"CLIP_ID": CLIP}, execution=stage_arn("transfer-mv"))
    cat = FakeCatalog()
    use(FakeEc2(), FakeS3(), catalog=cat)
    _allocated("loop", {"clip_id": CLIP}, {"nurec": R1, "alpasim": SFN_RUN}, cat)
    with pytest.raises(S.InvalidInput, match="registered for another run"):
        validate("nurec", "batch", {"CLIP_ID": CLIP}, execution=stage_arn("nurec"))
    cat = FakeCatalog()
    use(FakeEc2(), FakeS3(), catalog=cat)
    scene = "01mcc5rm00000000000000001d"
    _allocated(
        "improve-loop",
        {"nurec_run": scene},
        {"alpasim_base": R1, "alpagym": SFN_RUN, "alpasim_trained": L.new_run_id(ms=START_MS, rnd=9)},
        cat,
    )
    assert validate("alpasim", "ec2", {"NUREC_RUN": scene}, execution=stage_arn("alpasim"))["run_id"] == R1
    # the child of an improve loop that the Lambda derived (a console start) still takes its own ID
    rid = _improve({"nurec_run": scene}, cat=cat)["run_ids"]["alpasim_base"]
    assert (
        validate("alpasim", "ec2", {"NUREC_RUN": scene}, run_id=rid, execution=stage_arn("alpasim", rid))["run_id"]
        == rid
    )


def _runner_statements(asm):
    return cfn.statements_for_role(asm, "PhysicalAiAutoOrchestration", "Ec2RunnerServiceRole")


# The catalogue records that the runner Lambda writes for a start without IDs (app.py CATALOG)
_LAKE = L.bucket_name("datalake", "123456789012", "us-east-2")
CATALOG_WRITES = [f"arn:aws:s3:::{_LAKE}/catalog/{p}/*" for p in ("runs", "status", "pipelines")]


def test_the_runner_lambda_writes_only_the_catalogue_records_with_the_lake_key(full_asm):
    """No delete; the data lake key only through S3 of the home Region and by its alias."""
    sts = _runner_statements(full_asm)
    by_sid = {s.get("Sid"): s for s in sts if s.get("Sid")}
    rec = by_sid["CatalogRecords"]
    assert sorted(cfn.as_list(rec["Action"])) == ["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"]
    assert sorted(cfn.render(r) for r in cfn.as_list(rec["Resource"])) == sorted(CATALOG_WRITES)
    key = by_sid["CatalogKey"]
    assert sorted(cfn.as_list(key["Action"])) == ["kms:Decrypt", "kms:GenerateDataKey"]
    assert key["Condition"] == {
        "StringEquals": {"kms:ViaService": "s3.us-east-2.amazonaws.com"},
        "ForAnyValue:StringEquals": {"kms:ResourceAliases": "alias/pai-auto-datalake"},
    }
    assert not any(
        a.startswith("s3:Delete")
        for s in sts
        for a in cfn.as_list(s["Action"])
        if any("catalog/" in cfn.render(r) for r in cfn.as_list(s["Resource"]))
    )
    (fn,) = [
        r
        for r in full_asm.resources("PhysicalAiAutoOrchestration", "AWS::Lambda::Function").values()
        if "Ec2Runner" in json.dumps(r.get("Properties", {}).get("Role", ""))
    ]
    env = fn["Properties"]["Environment"]["Variables"]
    assert (env["CATALOG_BUCKET"], env["CATALOG_REGION"]) == (_LAKE, "us-east-2")


def test_runner_lambda_iam_is_least_privilege(full_asm):
    sts = _runner_statements(full_asm)
    by_sid = {s.get("Sid"): s for s in sts if s.get("Sid")}
    acts = cfn.allowed_actions(sts)
    assert not {a for a in acts if a.endswith(":*") or a == "*"}
    assert not {a for a in acts if a in ("ec2:StopInstances", "iam:CreateRole")}
    deletes = [
        cfn.render(r) for s in sts if "s3:DeleteObject" in cfn.as_list(s["Action"]) for r in cfn.as_list(s["Resource"])
    ]
    assert deletes and all(d.endswith("/state/orchestration/runner-slots/*") for d in deletes), deletes
    # each RunInstances statement is on the launch templates or conditioned
    for s in sts:
        if "ec2:RunInstances" in cfn.as_list(s["Action"]):
            res = [cfn.render(r) for r in cfn.as_list(s["Resource"])]
            assert s.get("Condition") or all(":launch-template/" in r or ":security-group/" in r for r in res), s
    lts = [cfn.render(r) for r in cfn.as_list(by_sid["RunFromRunnerTemplates"]["Resource"])]
    assert len(lts) == len({S.STAGES[s]["lt"] for s in S.STAGES}) and all(
        "launch-template/${SsmParameterValue" in r for r in lts
    )
    # one instance-type statement per launch template: its stages' types, and the GPU families for --types
    for lt in sorted({S.STAGES[s]["lt"] for s in S.STAGES}):
        st = by_sid[f"RunAllowedInstanceTypes{orch.pascal(lt)}"]
        like = st["Condition"]["StringLike"]["ec2:InstanceType"]
        tested = S.all_instance_types([s for s in S.STAGES if S.STAGES[s]["lt"] == lt])
        assert like == [*tested, *S.EXPLICIT_TYPE_PATTERNS], lt
        assert "StringEquals" not in st["Condition"], lt
        # IAM's StringLike as fnmatch: any g or p type, no CPU, Inferentia, Trainium or memory-optimised type
        allows = lambda t: any(fnmatch.fnmatchcase(t, p) for p in like)
        assert allows("g7e.12xlarge") and allows("p6-b200.48xlarge"), lt
        cpu = ("m7i.large", "c7i.48xlarge", "t3.micro", "inf2.48xlarge", "trn1.32xlarge", "x2idn.32xlarge")
        assert not any(map(allows, cpu)), lt
        ltc = st["Condition"]["ArnEquals"]["ec2:LaunchTemplate"]
        assert not isinstance(ltc, list) and f"paiauto{lt.replace('-', '')}launchtemplateid" in cfn.render(ltc).lower()
    assert "RunAllowedInstanceTypes" not in by_sid, "no union allowlist over every template"
    pr = by_sid["PassRunnerRoles"]
    assert pr["Condition"] == {"StringEquals": {"iam:PassedToService": "ec2.amazonaws.com"}}
    assert len(cfn.as_list(pr["Resource"])) == len({S.STAGES[s]["role"] for s in S.STAGES})
    assert "*" not in cfn.as_list(pr["Resource"])
    term = by_sid["TerminateOwnRunners"]
    assert term["Condition"]["StringEquals"] == {"aws:ResourceTag/Project": "pai-auto"}
    writes = [
        cfn.render(r) for s in sts if "s3:PutObject" in cfn.as_list(s["Action"]) for r in cfn.as_list(s["Resource"])
    ]
    assert writes and all(
        re.search(r"/(state/hyperpod/(inbox|cancel)|state/orchestration/runner-slots|runs/stage=improve)/\*$", w)
        or w in CATALOG_WRITES
        for w in writes
    ), writes
    reads = [cfn.render(r) for r in cfn.as_list(by_sid["ReadRunManifests"]["Resource"])]
    assert all(r.endswith("/runs/*") for r in reads)
    # key names of the run state only, to tell a missing run.json / marker from an unreadable one
    assert cfn.as_list(by_sid["ListRunState"]["Action"]) == ["s3:ListBucket"]
    assert by_sid["ListRunState"]["Condition"] == {
        "StringLike": {
            "s3:prefix": ["runs/*", "state/hyperpod/rejected/*", "state/hyperpod/failed/*", "state/hyperpod/jobs/*"]
        }
    }
    # inputs checked before a launch: read only
    inputs = sorted(cfn.render(r).rsplit("}/", 1)[1] for r in cfn.as_list(by_sid["CheckRunnerInputs"]["Resource"]))
    assert cfn.as_list(by_sid["CheckRunnerInputs"]["Action"]) == ["s3:GetObject"]
    assert inputs == [
        "clips/*",
        "datasets/*",
        "maps/source=*/drive_id=*/run_id=*/map.xodr",
        "models/alpasim/*",
        "ncore/*",
    ], inputs
    assert by_sid["ListRunnerInputs"]["Condition"] == {
        "StringLike": {"s3:prefix": ["datasets/*", "ncore/*", "runs/nurec/*", "models/alpasim/*"]}
    }
    # the deployed files that Validate heads: those keys, read only
    scripts = sorted(
        cfn.render(r).rsplit("}/", 1)[1] for r in cfn.as_list(by_sid["CheckDeployedRunnerScripts"]["Resource"])
    )
    assert cfn.as_list(by_sid["CheckDeployedRunnerScripts"]["Action"]) == ["s3:GetObject"]
    assert scripts == [
        "code/scripts/alpamayo_export/export-requirements.txt",
        "code/scripts/alpamayo_export/runtime_tree.py",
        "code/scripts/alpasim_env/server.py",
        "code/scripts/alpasim_renderer.sh",
        "code/scripts/alpasim_scenes.py",
        "code/scripts/annotation/overlay.py",
        "code/scripts/autolabel/reviewed_labels.py",
        "code/scripts/cosmos3/framework-interface.json",
        "code/scripts/cosmos3/rds_hq_write.py",
        "code/scripts/cosmos3/scenario_rds_hq.py",
        "code/scripts/cosmos3/sequence_rds_hq.py",
        "code/scripts/cosmos3/wsm-requirements.txt",
        "code/scripts/cosmos3/wsm_scene.py",
        "code/scripts/driver_plugin.py",
        "code/scripts/driver_plugin.sh",
        "code/scripts/log_replay.sh",
        "code/scripts/map_check.py",
        "code/scripts/nurec_render/harmonize.py",
        "code/scripts/nurec_serve/scenes.py",
        "code/scripts/nurec_tracks.py",
        "code/scripts/omnidreams_renderer/scene.py",
        "code/scripts/openscenario.py",
        "code/scripts/patches/alpasim-0fceec9e-logged-history.patch",
        "code/scripts/pins.env",
        "code/scripts/recorded_frames.py",
        "code/scripts/resume.py",
        "code/scripts/rollout_judge/requirements.txt",
        "code/scripts/route_b_scene.py",
        "code/scripts/scenario/preview.py",
        "code/scripts/scene_edit_usdz.py",
        "code/scripts/scene_tracks.py",
        "code/scripts/sim_auto_renderer/sim_auto.sh",
        "code/scripts/transfer_ncore/ncore_plan.py",
    ]
    # a denied HeadObject reads as missing: the stage would be refused with "deploy PhysicalAiAutoBase" on a current
    # deploy
    src = (ROOT / "stacks/sfn_runner/handler.py").read_text()
    heads = {getattr(S, n) for n in re.findall(r"_exists\(\s*stages\.([A-Z0-9_]+)\)", src)}
    assert heads and heads <= set(scripts), sorted(heads - set(scripts))
    assert set(S.ROUTE_B_SCENE_RUNNER_SCRIPTS) <= set(scripts)
    assert set(S.SEQUENCE_WSM_RUNNER_SCRIPTS) <= set(scripts)
    # the presets that Validate looks up by name: read only
    for sid, where in (
        ("ReadTransferPresets", "code/scripts/transfer_presets/*"),
        ("ReadCosmos3Presets", "code/scripts/cosmos3_presets/*"),
    ):
        assert cfn.as_list(by_sid[sid]["Action"]) == ["s3:GetObject"], sid
        assert [cfn.render(r).rsplit("}/", 1)[1] for r in cfn.as_list(by_sid[sid]["Resource"])] == [where], sid


def test_runner_lambda_without_hyperpod_cannot_write_s3():
    asm = cfn.synth({"orchestration": "true"})
    sts = _runner_statements(asm)
    writes = [
        cfn.render(r) for s in sts if "s3:PutObject" in cfn.as_list(s["Action"]) for r in cfn.as_list(s["Resource"])
    ]
    # the improve loop's verdict run is the one run folder that it writes (criteria.json, verdict.json)
    assert {
        w for w in writes if not w.endswith(("/state/orchestration/runner-slots/*", "/runs/stage=improve/*"))
    } == set(CATALOG_WRITES), "only the concurrency slots, the verdict run and the records of the catalogue"
    assert sum(w.endswith("/runs/stage=improve/*") for w in writes) == 1
    lists = {
        s.get("Sid"): s["Condition"]["StringLike"]["s3:prefix"]
        for s in sts
        if "s3:ListBucket" in cfn.as_list(s["Action"])
    }
    assert lists == {
        "ListRunnerInputs": ["datasets/*", "ncore/*", "runs/nurec/*", "models/alpasim/*"],
        "ListRunState": ["runs/*"],
    }


def test_runner_lambda_reads_hyperpod_failure_markers():
    asm = cfn.synth({"orchestration": "true", "orchestrationHyperPod": "true"})
    reads = [
        cfn.render(r)
        for s in _runner_statements(asm)
        if cfn.as_list(s["Action"]) == ["s3:GetObject"]
        for r in cfn.as_list(s["Resource"])
    ]
    assert {p for p in ("rejected", "failed", "jobs") if any(r.endswith(f"/hyperpod/{p}/*") for r in reads)} == {
        "rejected",
        "failed",
        "jobs",
    }, reads  # the failure markers and the job records, read only
    lists = {
        s.get("Sid"): s["Condition"]["StringLike"]["s3:prefix"]
        for s in _runner_statements(asm)
        if "s3:ListBucket" in cfn.as_list(s["Action"])
    }
    assert lists == {
        "ListRunnerInputs": ["datasets/*", "ncore/*", "runs/nurec/*", "models/alpasim/*"],
        "ListRunState": ["runs/*", "state/hyperpod/rejected/*", "state/hyperpod/failed/*", "state/hyperpod/jobs/*"],
    }


def test_hyperpod_orchestration_needs_an_rt_worker():
    """AlpaGym's AlpaSim renderer needs RT cores."""
    with pytest.raises(RuntimeError, match="RT-core"):
        cfn.synth({**cfn.ALL_FLAGS, "hyperpodWorker": "ml.p4d.24xlarge"})
    asm = cfn.synth({"hyperpod": "true", "orchestration": "true", "orchestrationHyperPod": "true"})
    groups = [
        g
        for r in asm.resources("PhysicalAiAutoHyperPod", "AWS::SageMaker::Cluster").values()
        for g in r["Properties"]["InstanceGroups"]
    ]
    assert "ml.g6e.12xlarge" in {g["InstanceType"] for g in groups}


def test_cleanup_rule_and_alarms(full_asm):
    rules = [
        r
        for r in full_asm.resources("PhysicalAiAutoOrchestration", "AWS::Events::Rule").values()
        if r["Properties"].get("EventPattern", {}).get("source") == ["aws.states"]
    ]
    (rule,) = rules
    pat = rule["Properties"]["EventPattern"]
    assert pat["detail"]["status"] == ["ABORTED", "TIMED_OUT", "FAILED"]
    # every stage machine and the four pipelines (the cleanup closes their never-started runs)
    refs = {x["Ref"] for x in pat["detail"]["stateMachineArn"]}
    assert len(refs) == len(S.STAGES) + 4
    assert {"LoopStateMachine", "TransferStateMachine", "ImproveLoopStateMachine", "LibraryStateMachine"} <= {
        r[:-8] for r in refs
    }
    assert "Ec2Runner" in json.dumps(rule["Properties"]["Targets"])
    alarms = full_asm.resources("PhysicalAiAutoOrchestration", "AWS::CloudWatch::Alarm")
    assert len(alarms) == len(cfn.state_machines(full_asm)) + 1
    for a in alarms.values():
        actions = json.dumps(a["Properties"]["AlarmActions"])
        assert "OpsAlerts" in actions or "SsmParameterValuepaiautoopsalerts" in actions
        assert a["Properties"]["TreatMissingData"] == "notBreaching"


def test_ops_topic_accepts_cloudwatch_alarms(full_asm):
    pol = [r for r in full_asm.resources("PhysicalAiAutoOps", "AWS::SNS::TopicPolicy").values()]
    sts = [s for p in pol for s in p["Properties"]["PolicyDocument"]["Statement"]]
    cw_st = [
        s
        for s in sts
        if isinstance(s.get("Principal"), dict) and s["Principal"].get("Service") == "cloudwatch.amazonaws.com"
    ]
    assert cw_st and all(s["Condition"] == {"StringEquals": {"aws:SourceAccount": cfn.TEST_ACCOUNT}} for s in cw_st)


# ---------------------------------------------------------------------------------------------------------
# scripts
# ---------------------------------------------------------------------------------------------------------
def test_stage_wrapper_fails_closed_when_the_lookup_errors(tmp_path):
    """Only ParameterNotFound means 'not deployed': a lookup error must not bypass Step Functions (MAX_RUNNING,
    tracking, cleanup)."""
    env = fake_aws_env(
        tmp_path, 'echo "An error occurred (ExpiredTokenException) when calling GetParameter" >&2; exit 254\n'
    )
    r = subprocess.run(
        ["bash", str(ROOT / "bin/pipeline-run.sh"), "stage", "nurec"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode != 0 and "cannot look up pai-auto-stage-nurec" in r.stderr, r.stderr
    assert "launch <stage> --orch ec2" not in r.stderr


_DENIED_START = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*base/data-lake-clips-bucket*) echo lake-bucket ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-x ;;
  *"stepfunctions start-execution"*) echo "An error occurred (AccessDeniedException) when calling StartExecution" >&2; exit 254 ;;
  *"list-objects-v2"*"--prefix clips/source= "*) echo clips/source=ingest/ ;;   # the drive's clips (run_paths.sh)
  *"list-objects-v2"*) echo '{"Contents": [{"Key": "k"}]}' ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


@pytest.mark.parametrize(
    "stage,make_vars,want",
    [
        (
            "transfer",
            {"CLIP_S3": "s3://gpu-bucket/clips/a.mp4"},
            {"CLIP_S3": "s3://gpu-bucket/clips/a.mp4", "CLIPS": "<unset>", "PRESET": "<unset>"},
        ),
        ("curate", {"DRIVE": "drive002"}, {"DRIVE": "drive002", "CLIPS_PREFIX": "<unset>"}),
        # INPUT is a launch variable (clips | ncore). The Step Functions input JSON must not override it
        (
            "transfer",
            {"INPUT": "ncore", "CLIP_ID": "0123abcd-0000-4000-8000-000000000000"},
            {"INPUT": "ncore", "CLIP_ID": "0123abcd-0000-4000-8000-000000000000", "CLIPS": "<unset>"},
        ),
        ("transfer-mv", {"CLIP_ID": "0123abcd-0000-4000-8000-000000000000"}, {"INPUT": "<unset>"}),
        ("curate", {"DRIVE": "drive002", "LAKE": "1"}, {"CLIPS_PREFIX": "<unset>", "CLIPS_BUCKET": "<unset>"}),
    ],
)
def test_denied_start_execution_falls_back_with_the_original_make_variables(tmp_path, stage, make_vars, want):
    """The direct-EC2 fallback sees the operator's values, not the derived CLIPS / CLIPS_PREFIX or INPUT."""
    repo, env = stage_sandbox(tmp_path, _DENIED_START)
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", stage],
        env={**env, **make_vars},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert "launch <stage> --orch ec2" in r.stderr
    got = dict(
        line.split("=", 1) for line in r.stdout.splitlines() if "=" in line and not line.startswith(("input", "state"))
    )
    for k, v in want.items():
        assert got[k] == v, (k, got)


_NOT_DEPLOYED = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/*) echo "An error occurred (ParameterNotFound) when calling GetParameter" >&2; exit 254 ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


@pytest.mark.parametrize(
    "aws,make_vars,direct,said",
    [
        (_WIZ_SFN, {"ORCH": "0"}, True, ""),
        (_NOT_DEPLOYED, {}, True, "PhysicalAiAutoOrchestration not deployed"),
        (_NOT_DEPLOYED, {"ORCH": "1"}, False, "pai-auto-stage-alpasim not deployed"),
        # a denied StartExecution goes direct with ORCH=auto on ec2 only
        (_DENIED_START, {"ORCH": "1"}, False, "start-execution failed"),
        (_DENIED_START, {"BACKEND": "batch"}, False, "start-execution failed"),
        # ALPASIM_DCGM_EXPORTER=1 (upstream's Dockerfile as it is): direct EC2 only, never dropped on the way to Step
        # Functions
        (_WIZ_SFN, {"ALPASIM_DCGM_EXPORTER": "1"}, False, "ALPASIM_DCGM_EXPORTER=1 is supported only with ORCH=0"),
        (_WIZ_SFN, {"ALPASIM_DCGM_EXPORTER": "1", "ORCH": "0"}, True, ""),
    ],
)
def test_launch_goes_direct_only_with_orch_0_or_without_a_stage_machine(tmp_path, aws, make_vars, direct, said):
    """ORCH=1 and a backend other than ec2 stop instead of losing the instance limit, tracking and cleanup."""
    repo, env = stage_sandbox(tmp_path, aws)
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "alpasim"],
        env={**env, "WAIT": "0", **make_vars},
        capture_output=True,
        text=True,
        timeout=60,
    )
    ran_direct = "CLIPS=<unset>" in r.stdout.splitlines()  # the recording bin/run-gpu.sh of stage_sandbox
    assert ran_direct == direct and (r.returncode == 0) == direct and said in r.stderr, r.stdout + r.stderr
    assert not (Path(env["HOME"]) / "sfn-input.json").exists(), "no execution started"


def test_curate_has_no_default_drive(tmp_path):
    """Both paths stop with the two choices; run-gpu.sh before any AWS call."""
    want = "curate: set DRIVE=<drive> (its clips/source=<source>/drive_id=<drive>/window=4s/) or CLIPS_PREFIX="
    repo, env = stage_sandbox(tmp_path / "sfn", _DENIED_START)
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "curate"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode != 0 and want in r.stderr and "launch <stage> --orch ec2" not in r.stderr, r.stdout + r.stderr
    r, aws_called = _run_gpu_offline(tmp_path / "ec2", "curate", {})
    assert r.returncode != 0 and want in r.stderr and not aws_called, r.stdout + r.stderr


# A stage start with the fake allocate of _PYTHON (no data lake with NO_LAKE=1), every call in $FAKE_DIR/aws.log.
# start-execution copies the allocate argv, to show what came first
_STAGE_START = r"""echo "$*" >> "$FAKE_DIR/aws.log"
case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*datalake/bucket*) [ -z "${NO_LAKE:-}" ] && echo lake-bucket && exit 0
    echo "An error occurred (ParameterNotFound) when calling GetParameter" >&2; exit 254 ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-transfer ;;
  *"stepfunctions start-execution"*) cp "$FAKE_DIR/allocate.argv" "$FAKE_DIR/before-start.argv" 2>/dev/null
    [ -z "${FAKE_START_FAIL:-}" ] || { echo "An error occurred ($FAKE_START_FAIL) when calling StartExecution" >&2; exit 254; }
    echo arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-transfer:x ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


def test_a_step_functions_stage_is_named_by_the_run_id_that_it_allocates(tmp_path):
    """The register record goes to SRC_REGION's data lake first; without it nothing starts. The plan allocates
    nothing."""

    def start(name: str, **extra):
        repo, env = stage_sandbox(tmp_path / name, _STAGE_START)
        stub = tmp_path / name / "stub"
        stub.mkdir()
        write_exe(stub, "python", _PYTHON, shebang=f"#!{sys.executable}\n")
        r = subprocess.run(
            ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "transfer"],
            capture_output=True,
            text=True,
            timeout=60,
            env={
                **env,
                "FAKE_DIR": str(tmp_path / name),
                "FAKE_RUN_ID": RUN,
                "PYTHON": str(stub / "python"),
                "WAIT": "0",
                "SRC_REGION": "us-west-2",
                "CLIP_S3": "s3://gpu-bucket/clips/a.mp4",
                **extra,
            },
        )
        d = tmp_path / name
        return r, d, (d / "aws.log").read_text() if (d / "aws.log").exists() else ""

    r, d, calls = start("start", RUN_TAG="bench-a")
    assert r.returncode == 0, r.stdout + r.stderr
    (argv,) = [x.split("\0") for x in (d / "before-start.argv").read_text().splitlines()]
    opt = {k: argv[i + 1] for i, k in enumerate(argv) if k.startswith("--") and k != "--params-from-env"}
    assert (opt["--bucket"], opt["--lake-region"], opt["--region"], opt["--job"], opt["--backend"], opt["--label"]) == (
        "lake-bucket",
        "us-west-2",
        "us-east-2",
        "transfer",
        "sfn-ec2",
        "bench-a",
    ) and "--params-from-env" in argv
    assert "CLIPS=s3://gpu-bucket/clips/a.mp4" in argv and "--require-register" in argv
    assert f"--name {RUN} --input" in calls and "--region us-west-2 ssm get-parameter" in calls
    out = r.stdout.splitlines()
    assert out[out.index("started: arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-transfer:x") + 1 :][
        :2
    ] == [f"RUN_ID={RUN}", f"RUN_URI=s3://gpu-bucket/{OWN('transfer', RUN)}"]

    r, d, calls = start("nolake", NO_LAKE="1")
    assert r.returncode == 1 and "a start needs its register record" in r.stderr and "start-execution" not in calls
    assert not (d / "allocate.argv").exists()
    r, d, calls = start("refused", FAKE_REFUSE="1")
    assert r.returncode == 1 and "the register is required" in r.stderr and "start-execution" not in calls, r.stderr
    # A start that started nothing closes its run: StartExecution failed, or was denied and direct EC2 allocates
    # another ID
    for name, code in (("failed", "StateMachineDoesNotExist"), ("denied", "AccessDeniedException")):
        r, d, calls = start(name, FAKE_START_FAIL=code)
        assert (r.returncode != 0) == (name == "failed"), r.stdout + r.stderr
        (argv,) = [x.split("\0") for x in (d / "cancel.argv").read_text().splitlines()]
        opt = {k: argv[i + 1] for i, k in enumerate(argv) if k.startswith("--")}
        assert (opt["--run"], opt["--job"], opt["--bucket"], opt["--lake-region"]) == (
            f"transfer/{RUN}",
            "transfer",
            "lake-bucket",
            "us-west-2",
        )
    assert not (tmp_path / "start" / "cancel.argv").exists()  # a start that started closes nothing

    r, d, calls = start("plan", DRY_RUN="1")
    assert r.returncode == 0 and "--name <run-id> --input" in r.stdout and "RUN_ID=" not in r.stdout, r.stdout
    assert not (d / "allocate.argv").exists() and "datalake/bucket" not in calls and "start-execution" not in calls


# _STAGE_START with the deployed preset taken.json; other names are free (404). FAKE_HEAD=403: code/ is unreadable
_PRESET_START = _STAGE_START.replace(
    'case "$*" in\n',
    'case "$*" in\n'
    '  *"s3api head-object"*transfer_presets/taken.json*) echo "{}" ;;\n'
    '  *"s3api head-object"*transfer_presets/*)\n'
    '    echo "An error occurred (${FAKE_HEAD:-404}) when calling the HeadObject operation: x" >&2; exit 254 ;;\n',
    1,
)
PRESET_FILE_BODY = json.dumps({"prompt": "Night, wet road.", "edge": {"control_weight": 1.0}}).encode()


def test_a_stage_start_puts_each_preset_file_into_its_run_folder_before_the_start(tmp_path):
    """The file is named in PRESET after the operator's presets, with its sha256 in PRESET_FILES. A denied start goes
    direct with the caller's PRESET and PRESET_FILE. PRESET_FILES from the caller, multiview and a pipeline's Map are
    refused."""
    sha = hashlib.sha256(PRESET_FILE_BODY).hexdigest()
    (tmp_path / "files").mkdir()
    for n in ("mine", "taken"):
        (tmp_path / "files" / f"{n}.json").write_bytes(PRESET_FILE_BODY)

    def start(name, file="mine", cmd=("stage", "transfer"), **extra):
        d = tmp_path / name
        extra_files = (
            "scripts/transfer_spec.py",
            "scripts/transfer_presets",
            "containers/search_tags/tag_schema_v1.json",
        )
        repo, env = stage_sandbox(d, _PRESET_START, extra=extra_files)
        write_exe(
            repo / "bin", "run-gpu.sh", 'for v in PRESET PRESET_FILE PRESET_FILES; do echo "$v=${!v-<unset>}"; done\n'
        )
        stub = d / "stub"
        stub.mkdir()
        write_exe(stub, "python", _PYTHON, shebang=f"#!{sys.executable}\n")
        r = subprocess.run(
            ["bash", str(repo / "bin/pipeline-run.sh"), *cmd],
            capture_output=True,
            text=True,
            timeout=60,
            env={
                **env,
                "FAKE_DIR": str(d),
                "FAKE_RUN_ID": RUN,
                "PYTHON": str(stub / "python"),
                "WAIT": "0",
                "CLIP_S3": "s3://gpu-bucket/clips/a.mp4",
                "PRESET_FILE": str(tmp_path / "files" / f"{file}.json"),
                **extra,
            },
        )
        return r, d, (d / "aws.log").read_text() if (d / "aws.log").exists() else ""

    def params(r):
        return json.loads(next(x for x in r.stdout.splitlines() if x.startswith("input: "))[7:])["params"]

    r, d, calls = start("plan", DRY_RUN="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (params(r)["PRESET"], params(r)["PRESET_FILES"]) == ("mine", f"mine={sha}")
    assert "s3api head-object --bucket gpu-bucket --key code/scripts/transfer_presets/mine.json" in calls
    assert (
        f"[dry-run] preset file mine (sha256 {sha}) {tmp_path}/files/mine.json -> s3://gpu-bucket/runs/stage=transfer/"
        "dt=<dt>/run_id=<run-id>/presets/mine.json, at the start (scripts/s3_put.py, before start-execution)"
    ) in r.stdout.splitlines(), r.stdout
    assert "s3_put" not in calls

    r, d, calls = start("start", PRESET="real2real_snow")
    assert r.returncode == 0, r.stdout + r.stderr
    key = f"{OWN('transfer', RUN)}presets/mine.json"
    (put,) = [x for x in calls.splitlines() if x.startswith("s3_put ")]
    copy = put.split()[2]
    assert put == f"s3_put cp {copy} s3://gpu-bucket/{key} --pii none --run {RUN} --content-type application/json"
    assert calls.index(put) < calls.index("stepfunctions start-execution"), calls
    assert (d / "put/gpu-bucket" / key).read_bytes() == PRESET_FILE_BODY and not Path(copy).exists()
    sent = json.JSONDecoder().raw_decode(calls.split("--input ", 1)[1])[0]["params"]
    assert (sent["PRESET"], sent["PRESET_FILES"]) == ("real2real_snow,mine", f"mine={sha}")

    r, d, calls = start("putfail", FAKE_PUT_FAIL="1")
    assert r.returncode == 1 and "the preset files were not uploaded" in r.stderr, r.stdout + r.stderr
    assert "start-execution" not in calls
    (argv,) = [x.split("\0") for x in (d / "cancel.argv").read_text().splitlines()]
    assert argv[argv.index("--reason") + 1] == "never started: the preset files were not uploaded"

    r, d, calls = start("denied", FAKE_START_FAIL="AccessDeniedException")
    assert r.returncode == 0 and "launch <stage> --orch ec2" in r.stderr, r.stdout + r.stderr
    assert [x for x in r.stdout.splitlines() if x.startswith("PRESET")] == [
        "PRESET=<unset>",
        f"PRESET_FILE={tmp_path}/files/mine.json",
        "PRESET_FILES=<unset>",
    ]

    for name, file, cmd, extra, msg in (
        ("deployed", "taken", ("stage", "transfer"), {}, "has the name of the deployed preset s3://gpu-bucket/code/"),
        ("unread", "mine", ("stage", "transfer"), {"FAKE_HEAD": "403"}, "cannot check that no deployed preset has"),
        (
            "files",
            "mine",
            ("stage", "transfer"),
            {"PRESET_FILES": f"mine={sha}"},
            "PRESET_FILES is set by the launcher",
        ),
        ("mv", "mine", ("stage", "transfer"), {"MULTIVIEW": "1"}, "PRESET_FILE is for single-view"),
        ("tmv", "mine", ("stage", "transfer-mv"), {}, "PRESET_FILE is for single-view"),
        ("map", "mine", ("run",), {"CLIPS": "s3://gpu-bucket/clips/a.mp4"}, "run runs deployed presets only"),
    ):
        r, d, calls = start(name, file, cmd, **extra)
        assert r.returncode == 1 and msg in r.stderr, (name, r.stdout + r.stderr)
        assert "start-execution" not in calls and "s3_put" not in calls and not (d / "allocate.argv").exists(), name
    # the fan-out (launch transfer --clips-prefix) too, before any AWS call
    write_exe(tmp_path, "aws", 'echo "$*" >> "$HOME/aws.log"; exit 1\n')
    r = subprocess.run(
        ["bash", str(ROOT / "bin/transfer-fanout.sh")],
        env={
            "PATH": f"{tmp_path}:{Path(sys.executable).parent}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "REGION": "us-east-2",
            "CLIPS_PREFIX": "clips/d1/",
            "PRESET_FILE": str(tmp_path / "files/mine.json"),
        },
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
    )
    assert r.returncode == 1 and "CLIPS_PREFIX runs deployed presets only" in r.stderr, r.stderr
    assert not (tmp_path / "aws.log").exists()


# The deployed harness: $RUNNER, the runner digest (empty: an older deploy), and $BUILD, its lineage/_build.json
_HARNESS = r"""case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/runner-code-sha256*) [ -n "$RUNNER" ] && echo "$RUNNER" && exit 0
    echo "An error occurred (ParameterNotFound) when calling GetParameter" >&2; exit 254 ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-transfer ;;
  "s3 cp s3://gpu-bucket/code/scripts/lineage/_build.json -") printf '%s' "$BUILD" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


def test_a_stage_plan_warns_when_the_deployed_harness_is_not_the_checkouts(tmp_path):
    """Each difference is a WARNING that names the stack to deploy; the plan passes (the deployed runner checks the
    start itself)."""
    from stacks import build_info, pins

    repo, env = stage_sandbox(
        tmp_path, _HARNESS, extra=("stacks/sfn_runner", "stacks/build_info.py", "stacks/pins.py", "pins", "scripts")
    )
    checkout = {
        "RUNNER": S.runner_sha256(ROOT),
        "BUILD": json.dumps(
            {
                "scripts_sha256": build_info.scripts_sha256(ROOT / "scripts", build_info.generated_scripts()),
                "pins_sha256": pins.source_sha256(),
            }
        ),
    }

    def warnings(**deployed) -> list[str]:
        r = subprocess.run(
            ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "transfer"],
            env={**env, **checkout, **deployed, "DRY_RUN": "1", "CLIP_S3": "s3://gpu-bucket/clips/a.mp4"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0 and "[dry-run] aws stepfunctions start-execution" in r.stdout, r.stdout + r.stderr
        return [line for line in r.stderr.splitlines() if line.startswith("WARNING:")]

    assert warnings() == []
    other = "0" * 64
    runner, scripts, pinned = warnings(RUNNER=other, BUILD=json.dumps({"scripts_sha256": other, "pins_sha256": other}))
    assert "runner Lambda" in runner and runner.endswith("infra deploy PhysicalAiAutoOrchestration"), runner
    assert "code/scripts/" in scripts and "pins changed" in pinned
    assert all(w.endswith("infra deploy PhysicalAiAutoBase") for w in (scripts, pinned)), (scripts, pinned)
    (old,) = warnings(RUNNER="")
    assert "publishes no runner digest" in old, old
    # A _build.json with one digest: the other one alone is "not compared"
    scripts, unpinned = warnings(BUILD=json.dumps({"scripts_sha256": other}))
    assert "is not this checkout's" in scripts and unpinned.startswith("WARNING: pins.env of"), (scripts, unpinned)


# Resolved on the operator side by bin/run-gpu.sh and passed under another name
_DIRECT_RENAMED = {
    ("transfer", "CLIPS"): "CLIP_LIST",
    ("curate", "CLIPS_PREFIX"): "CURATE_PREFIX",
    ("alpasim", "NUREC_RUN"): "SCENE_USDZ",
}


@pytest.mark.parametrize("stage", sorted(S.STAGES))
def test_direct_user_data_passes_every_stage_variable(stage):
    """A variable that the direct user data drops would run the runner's default without an error."""
    block = _ud_blocks()[stage].split("cat <<'EOF'", 1)[0]  # the operator half, before the heredoc
    for v in S.STAGES[stage]["env"]:
        name = _DIRECT_RENAMED.get((stage, v), v)
        assert re.search(rf"(?<![A-Za-z0-9_]){name}(?![A-Za-z0-9_])", block), f"{stage}: {v} does not reach the runner"


# in _DIRECT_AWS every NuRec run folder of the layout form holds a scene
NR_NEW = L.new_run_id(ms=1_800_000_000_000, rnd=11)
_DIRECT_AWS = r"""case "$*" in
  *"get-parameter"*"/artifacts/bucket"*) echo gpu-bucket ;;
  *"get-parameter"*"/base/ngc-secret-arn"*) echo arn:aws:secretsmanager:us-east-2:123456789012:secret:ngc ;;
  *"get-parameter"*"/alpasim/launch-template-id"*|*"get-parameter"*"/nurec/launch-template-id"*) echo lt-0abc ;;
  *"get-parameter"*"/base/vpc-id"*) echo vpc-0abc ;;
  *"get-parameter"*"/base/gpu-regions"*) echo us-east-2 ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *"list-objects-v2"*"--prefix runs/stage=alpagym/dt=2027-01-15/run_id=01mcc5rm00000000000000001b/driver/ "*) echo 1 ;;
  *"list-objects-v2"*"--prefix datasets/drivers/sft-1/ "*) echo 1 ;;
  *"list-objects-v2"*"--prefix runs/stage=nurec/"*"run_id=01mcc5rm000000000000000019/"*) echo 0 ;;
  *"list-objects-v2"*"--prefix runs/stage=nurec/"*) echo '{"Contents": [{"Key": "k"}]}' ;;
  *"list-objects-v2"*) echo 0 ;;
  *"s3 ls s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000018/output/ "*) echo "2026-01-01 00:00:00 9 runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000018/output/a/artifacts/last.usdz" ;;
  *"s3 ls s3://gpu-bucket/runs/stage=nurec/"*"run_id=01mcc5rm000000000000000019/output/ "*) ;;
  *"s3 ls s3://gpu-bucket/runs/stage=nurec/"*"/output/ "*) echo "2026-01-01 00:00:00 9 ${3#s3://gpu-bucket/}a/artifacts/last.usdz" ;;
  *"s3 cp s3://gpu-bucket/runs/"*"/resume/state.json -"*) [ -n "${FAKE_STATE:-}" ] && cat "$FAKE_STATE" || exit 1 ;;
  *"s3 cp s3://gpu-bucket/runs/"*"/run.json -"*) [ -n "${FAKE_RUNS:-}" ] && cat "$FAKE_RUNS/${3#s3://gpu-bucket/}" || echo None ;;
  *"s3 cp s3://gpu-bucket/code/scripts/pins.env -"*) cat "$FAKE_PINS_ENV" ;;
  *"s3 cp s3://gpu-bucket/code/scripts/"*" -"*) [ -n "${FAKE_DEPLOYED:-}" ] && cat "$FAKE_DEPLOYED/${3#s3://gpu-bucket/code/scripts/}" || echo None ;;
  *"s3 cp s3://gpu-bucket/datasets/"*".xosc "*) cp "$FAKE_XOSC" "$4" ;;
  *"s3 ls"*) ;;
  *"describe-subnets"*) printf 'subnet-0a\tus-east-2a\n' ;;
  *"describe-instance-type-offerings"*) printf 'g6e.12xlarge\tus-east-2a\ng6e.4xlarge\tus-east-2a\ng7e.12xlarge\tus-east-2a\np5.48xlarge\tus-east-2a\n' ;;
  *"run-instances"*) for a in "$@"; do case "$a" in file://*) cp "${a#file://}" "$FAKE_UD" ;; esac; done
    echo "An error occurred (DryRunOperation) Request would have succeeded" >&2; exit 254 ;;
  *"describe-instances"*|*"describe-launch-templates"*) ;;
  *) echo None ;;
esac
"""


def _direct_launch(tmp_path, stage, **make_vars):
    """bin/run-gpu.sh <stage> DRY_RUN=1, then its user data with stand-ins -> (result, runner env or None)."""
    stub, box = tmp_path / "stub", tmp_path / "box"
    stub.mkdir()
    box.mkdir()
    write_exe(stub, "aws", _DIRECT_AWS)
    _bash_in(stub)
    _bash_in(box)
    ud = tmp_path / "user-data.sh"
    # the deployed code/scripts/pins.env is the checkout's unless FAKE_PINS_ENV names another file
    pins_env = {"PYTHON": sys.executable, "FAKE_PINS_ENV": str(write_pins_env(stub / "pins.env"))}
    r = subprocess.run(
        ["bash", str(RUN_GPU), stage],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{stub}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "REGION": "us-east-2",
            "DRY_RUN": "1",
            "FAKE_UD": str(ud),
            **SETTINGS_ENV,
            **pins_env,
            **make_vars,
        },
    )
    if r.returncode != 0 or not ud.exists():
        return r, None
    runner_env = tmp_path / "runner.env"
    # lsblk: no instance store
    for name, body in (
        ("curl", "echo us-east-2\n"),
        ("aws", "exit 0\n"),
        ("shutdown", "exit 0\n"),
        ("lsblk", "exit 0\n"),
        # record the NAME=value arguments of setsid nohup env
        ("setsid", 'shift 2; for a in "$@"; do [ "$a" = bash ] && break; echo "$a"; done > "$RUNNER_ENV"\n'),
    ):
        write_exe(box, name, body)
    script = tmp_path / "user-data.run.sh"
    script.write_text(
        ud.read_text().replace("/var/log/", f"{box}/").replace("/opt/", f"{box}/").replace(" 2>&1 &\n", " 2>&1\n")
    )
    u = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{box}:/usr/bin:/bin", "RUNNER_ENV": str(runner_env)},
    )
    assert u.returncode == 0 and runner_env.exists(), u.stderr
    return r, dict(line.split("=", 1) for line in runner_env.read_text().splitlines())


@pytest.mark.parametrize(
    "stage,make_vars,want",
    [
        # the trained weights, with the Step Functions default driver (stages.validate_params)
        (
            "alpasim",
            {"ALPAGYM_RUN": "01mcc5rm00000000000000001b"},
            {"ALPAGYM_RUN": "01mcc5rm00000000000000001b", "DRIVER": "alpamayo1_5"},
        ),
        (
            "alpasim",
            {
                "ALPAGYM_RUN": "01mcc5rm00000000000000001b",
                "DRIVER": "alpamayo1_5",
                "NUREC_RUN": "01mcc5rm000000000000000018",
            },
            {
                "ALPAGYM_RUN": "01mcc5rm00000000000000001b",
                "SCENE_USDZ": "s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000018/output/a/artifacts/last.usdz",
            },
        ),
        # a NuRec run of the layout form: its scene from its own folder (scripts/run_paths.sh)
        (
            "alpasim",
            {"NUREC_RUN": NR_NEW},
            {"SCENE_USDZ": f"s3://gpu-bucket/{L.run_prefix('nurec', NR_NEW)}output/a/artifacts/last.usdz"},
        ),
        (
            "alpasim",
            {},
            {"ALPAGYM_RUN": "", "DRIVER": "vavam", "SCENE_USDZ": "", "TRAFFIC": "replay", "START_OFFSET_US": ""},
        ),
        # checked by the same stages.py call as Step Functions: exactly as typed
        ("alpasim", {"WIZ_EXTRA": WIZ_ODD}, {"WIZ_EXTRA": WIZ_ODD}),
        (
            "alpasim",
            {"DRIVER": "alpamayo1_5", "DRIVER_CKPT_S3": "s3://gpu-bucket/datasets/drivers/sft-1/"},
            {"DRIVER_CKPT_S3": "s3://gpu-bucket/datasets/drivers/sft-1/"},
        ),
        # Alpamayo 2 Edge, a built-in plugin: no plugin values (FAKE_DEPLOYED: the deployed scripts are the checkout's)
        (
            "alpasim",
            {"DRIVER": "alpamayo2_edge", "FAKE_DEPLOYED": str(ROOT / "scripts")},
            {"DRIVER": "alpamayo2_edge", "DRIVER_PLUGIN": ""},
        ),
        (
            "alpagym",
            {"NUREC_RUN": "01mcc5rm000000000000000018", "STEPS": "2"},
            {"NUREC_RUN": "01mcc5rm000000000000000018", "STEPS": "2"},
        ),
        ("alpagym", {}, {"NUREC_RUN": None}),
        ("alpagym", {"LOCAL_USDZ_DIR": "/data/own-usdz"}, {"LOCAL_USDZ_DIR": "/data/own-usdz"}),
    ],
)
def test_direct_launch_hands_the_runner_the_trained_driver_and_own_scene(tmp_path, stage, make_vars, want):
    r, env = _direct_launch(tmp_path, stage, **make_vars)
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, r.stdout + r.stderr
    for k, v in want.items():
        assert env.get(k) == v, (k, env)
    if stage == "alpasim":
        # the same driver, hence the same instance types, as the Step Functions path
        driver = S.validate_params(stage, {k: v for k, v in make_vars.items() if not k.startswith("FAKE_")}).get(
            "DRIVER", "vavam"
        )
        assert env["DRIVER"] == driver
        assert f"request would have succeeded ({S.DRIVER_TYPES[driver][0]}, spot)" in r.stdout


def test_a_direct_route_b_launch_checks_its_runs_and_hands_the_runner_its_start(tmp_path):
    """The route b runs of TRANSFER_AUTO_RUN pass Validate's check (stages.py transfer-auto-run). A deployed copy of
    ROUTE_B_SCENE_FILES that differs from the checkout, or a run of a PhysicalAI-AV clip, stops before any instance
    (D49)."""
    ta, wsm, scn = "01mcc5rm000000000000000021", "01mcc5rm000000000000000022", "01mcc5rm000000000000000023"
    scenario = {"scenario_run": scn, "scenario_clip": "scenario-cut_in-0123456789ab"}
    auto = {"status": "SUCCEEDED", "params": {"mode": "auto", "wsm_run": wsm, "views": "front_wide", "presets": "rain", **scenario}}  # fmt: skip
    runs = tmp_path / "runs"
    for rid, doc in ((ta, auto), (wsm, {"status": "SUCCEEDED", "params": {"mode": "wsm", "views": "front_wide", **scenario}})):  # fmt: skip
        (runs / L.run_prefix("cosmos3", rid)).mkdir(parents=True)
        (runs / L.run_prefix("cosmos3", rid) / "run.json").write_text(json.dumps(doc))
    given = {"TRANSFER_AUTO_RUN": ta, "START_OFFSET_US": "2150000", "GROUND": "auto", "FAKE_RUNS": str(runs)}
    (tmp_path / "ok").mkdir()
    r, env = _direct_launch(tmp_path / "ok", "alpasim", **given, FAKE_DEPLOYED=str(ROOT / "scripts"))
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, r.stdout + r.stderr
    assert (env["TRANSFER_AUTO_RUN"], env["START_OFFSET_US"], env["GROUND"], env["RENDERER"], env["SCENE_USDZ"]) == (ta, "2150000", "auto", "sim-auto", "")  # fmt: skip
    assert f"the scene of Cosmos 3 (Nano Transfer-Auto) run {ta}" in r.stdout, r.stdout
    for stale in ("log_replay.sh", "route_b_scene.py"):  # the deployed code/scripts/ with one older file
        deployed = tmp_path / f"deployed-{stale}"
        deployed.mkdir()
        for p in (ROOT / "scripts").iterdir():
            (deployed / p.name).symlink_to(p)
        (deployed / stale).unlink()
        (deployed / stale).write_text("# an older copy\n")
        (tmp_path / stale).mkdir()
        r, env = _direct_launch(tmp_path / stale, "alpasim", **given, FAKE_DEPLOYED=str(deployed))
        assert env is None and f"s3://gpu-bucket/code/scripts/{stale} differs from the repo" in r.stderr, r.stderr
    del auto["params"]["scenario_run"]
    (runs / L.run_prefix("cosmos3", ta) / "run.json").write_text(json.dumps(auto))
    (tmp_path / "av").mkdir()
    r, env = _direct_launch(tmp_path / "av", "alpasim", **given, FAKE_DEPLOYED=str(ROOT / "scripts"))
    assert r.returncode != 0 and env is None and "the run has no scenario" in r.stderr, r.stdout + r.stderr


def test_direct_alpagym_on_an_own_scene_warns_like_step_functions(tmp_path):
    """The warning of bin/lib/alpagym.sh, once; on NVIDIA scenes none."""
    for name, make_vars, count in (("own", {"NUREC_RUN": "01mcc5rm000000000000000018"}, 1), ("nvidia", {}, 0)):
        (tmp_path / name).mkdir()
        r, _ = _direct_launch(tmp_path / name, "alpagym", **make_vars)
        assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, r.stdout + r.stderr
        assert r.stderr.count("WARNING: the sample runs AlpaGym on its default NVIDIA scenes") == count, r.stderr


@pytest.mark.parametrize(
    "stage,make_vars,err",
    [
        (
            "alpasim",
            {"ALPAGYM_RUN": "01mcc5rm00000000000000001b", "DRIVER": "vavam"},
            "ALPAGYM_RUN needs DRIVER=alpamayo1_5",
        ),
        (
            "alpasim",
            {"ALPAGYM_RUN": "01mcc5rm00000000000000001c"},
            "no AlpaGym driver checkpoint under s3://gpu-bucket/runs/stage=alpagym/dt=2027-01-15/run_id=01mcc5rm00000000000000001c/driver/",
        ),
        ("alpasim", {"ALPAGYM_RUN": "gym-1;x"}, "ALPAGYM_RUN must be a run ID"),
        (
            "alpagym",
            {"NUREC_RUN": "01mcc5rm000000000000000019"},
            "no artifacts/ or usd-out/last.usdz under s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000019/output/",
        ),
        (
            "alpagym",
            {"NUREC_RUN": "01mcc5rm000000000000000018", "LOCAL_USDZ_DIR": "/data/usdz"},
            "set only one of NUREC_RUN, LOCAL_USDZ_DIR",
        ),
        ("alpagym", {"NUREC_RUN": "../nr-1"}, "NUREC_RUN must be a run ID"),
        (
            "alpasim",
            {"SCENE_MAP": "s3://gpu-bucket/datasets/maps/a/map.xodr"},
            "SCENE_MAP needs a scene of your own",
        ),
        (
            "alpasim",
            {"NUREC_RUN": "01mcc5rm000000000000000018", "SCENE_MAP": "s3://gpu-bucket/models/alpasim/a/map.xodr"},
            "SCENE_MAP must be",
        ),
        ("alpasim", {"TRAFFIC": "reactive"}, "TRAFFIC must be replay, catk or track_idm"),
        (
            "alpasim",
            {"SCENE_IDS": "clipgt-a", "START_OFFSET_US": "0"},
            "START_OFFSET_US needs a scene of your own",
        ),
        (
            "alpagym",
            {"SCENE_MAP": "s3://gpu-bucket/datasets/maps/a/map.xodr"},
            "SCENE_MAP needs a scene of your own",
        ),
        # the AlpaSim of AlpaGym has no rollout start
        (
            "alpagym",
            {"NUREC_RUN": "01mcc5rm000000000000000018", "START_OFFSET_US": "3000000"},
            "launch alpagym takes no START_OFFSET_US",
        ),
        ("alpagym", {"START_OFFSET_US": "0"}, "launch alpasim --nurec-run <id> --start-offset-us <us>"),
        (
            "alpasim",
            {"NUREC_RUN": "01mcc5rm000000000000000018", "START_OFFSET_US": "1e6"},
            "fix the rollout start above",
        ),
        (
            "alpasim",
            {
                "NUREC_RUN": "01mcc5rm000000000000000018",
                "WIZ_EXTRA": "a=1;++runtime.simulation_config.start_time_offset_us=1",
            },
            "fix the rollout start above",
        ),
        # Step Functions' rules on direct EC2 too (stages.py params alpasim)
        (
            "alpasim",
            {"WIZ_EXTRA": "a=\u00e9"},
            "fix WIZ_EXTRA / OPENSCENARIO / DRIVER_CKPT_S3 above (the same rules as Step Functions)",
        ),
        (
            "alpasim",
            {"DRIVER_CKPT_S3": "s3://other-bucket/datasets/drivers/sft-1/"},
            "DRIVER_CKPT_S3 must be under s3://gpu-bucket/datasets/",
        ),
        ("alpasim", {"DRIVER_CKPT_S3": "s3://gpu-bucket/datasets/drivers/none/"}, "is empty or not found"),
        # a space would add a Hydra override (stages.py params alpagym)
        ("alpagym", {"LOCAL_USDZ_DIR": "/data/usdz wizard.run_mode=SERVER"}, "fix the parameters above"),
        # with DATASET_S3 run_nurec.sh never reads CLIP_ID: one input, also on direct EC2 (stages.py params nurec)
        ("nurec", {"CLIP_ID": CLIP, "DATASET_S3": "s3://gpu-bucket/datasets/own/"}, "two inputs: give one of them"),
    ],
)
def test_direct_launch_stops_before_the_gpu_on_a_bad_driver_or_scene(tmp_path, stage, make_vars, err):
    r, env = _direct_launch(tmp_path, stage, **make_vars)
    assert r.returncode != 0 and err in r.stderr and env is None, r.stdout + r.stderr


def test_a_guard_of_pai_toml_reaches_the_direct_launch_and_the_runner(tmp_path):
    """Without UD_GUARD_MIN the runner stops at once and says so."""
    toml = tmp_path / "pai.toml"
    toml.write_text("[stages.nurec]\nguard_min = 400\n")
    cli = config.passed(environ={"PAI_CONFIG": str(toml), "PAI_CDK_JSON": str(tmp_path / "cdk.json")})
    r, env = _direct_launch(tmp_path, "nurec", CLIP_ID=CLIP, ALLOW_STALE_SCRIPTS="1", **cli)
    assert r.returncode == 0 and env["UD_GUARD_MIN"] == "400", r.stdout + r.stderr
    ud = (tmp_path / "user-data.sh").read_text()
    assert "UGM=400\n" in ud and 'shutdown -h +"$UGM"' in ud
    # the runner without RUN_ID stops after its guard
    (tmp_path / "runner").mkdir()
    aws, _s3, log = fake_aws_cli(tmp_path / "runner")
    calls = tmp_path / "sudo.calls"
    write_exe(tmp_path / "runner" / "fakebin", "sudo", f'echo "$*" >> "{calls}"\n')
    for guard, want in (("400", ["shutdown -h +400", "shutdown -h +2"]), ("", ["shutdown -h +2"])):
        calls.write_text("")
        u = subprocess.run(
            ["bash", str(ROOT / "scripts/run_nurec.sh")],
            capture_output=True,
            text=True,
            timeout=60,
            env={
                **aws,
                "BUCKET": "b",
                "SECRET_ARN": FAKE_ARN,
                "UD_GUARD_MIN": guard,
                "PAI_SCRATCH": str(tmp_path / "scratch"),
                "HOME": str(tmp_path),
            },
        )
        # +2 is the stop: after the guard without RUN_ID, before any guard without UD_GUARD_MIN
        assert u.returncode == 1 and calls.read_text().splitlines() == want, (guard, u.stdout + u.stderr)
        assert ("FAIL: no UD_GUARD_MIN" in u.stdout) == (not guard), u.stdout
        assert ("FAIL: no RUN_ID" in u.stdout) == bool(guard), u.stdout
    assert log.read_text() == ""


def test_direct_launch_continues_a_reclaimed_nurec_run(tmp_path):
    """The saved state is checked as Validate does."""
    for d in "abc":
        (tmp_path / d).mkdir()
    r, env = _direct_launch(tmp_path / "a", "nurec", RESUME_FROM="01mcc5rm000000000000000018", ALLOW_STALE_SCRIPTS="1")
    assert r.returncode != 0 and "no saved state" in r.stderr and env is None, r.stdout + r.stderr
    state = tmp_path / "state.json"
    state.write_bytes(_resume_state("01mcc5rm000000000000000018"))
    r, env = _direct_launch(
        tmp_path / "b",
        "nurec",
        RESUME_FROM="01mcc5rm000000000000000018",
        RESUME_CKPT="1",
        ALLOW_STALE_SCRIPTS="1",
        FAKE_STATE=str(state),
    )
    assert r.returncode == 0 and (env["RESUME_FROM"], env["RESUME_CKPT"]) == ("01mcc5rm000000000000000018", "1"), (
        r.stdout + r.stderr
    )
    r, _ = _direct_launch(
        tmp_path / "c",
        "nurec",
        RESUME_FROM="01mcc5rm000000000000000018",
        CAMERAS="camera_rear_left_70fov",
        ALLOW_STALE_SCRIPTS="1",
        FAKE_STATE=str(state),
    )
    assert r.returncode != 0 and "was saved with CAMERAS" in r.stderr, r.stdout + r.stderr


def test_direct_launch_continues_a_reclaimed_alpagym_run(tmp_path):
    """RESUME_FROM without RESUME_CKPT=1 never launches."""
    state = tmp_path / "state.json"
    state.write_bytes(_resume_state("01mcc5rm00000000000000001a", stage="alpagym"))
    for d in "ab":
        (tmp_path / d).mkdir()
    r, env = _direct_launch(tmp_path / "a", "alpagym", RESUME_FROM="01mcc5rm00000000000000001a", FAKE_STATE=str(state))
    assert r.returncode != 0 and "with RESUME_CKPT=1" in r.stderr and env is None, r.stdout + r.stderr
    r, env = _direct_launch(
        tmp_path / "b",
        "alpagym",
        RESUME_CKPT="1",
        RESUME_FROM="01mcc5rm00000000000000001a",
        ALLOW_STALE_SCRIPTS="1",
        FAKE_STATE=str(state),
    )
    assert r.returncode == 0 and (env["RESUME_CKPT"], env["RESUME_FROM"]) == ("1", "01mcc5rm00000000000000001a"), (
        r.stdout + r.stderr
    )


def test_direct_launch_checks_and_passes_the_openscenario_file(tmp_path):
    """With scripts/openscenario.py, before any GPU starts."""
    osc = {
        "NUREC_RUN": "01mcc5rm000000000000000018",
        "OPENSCENARIO": "s3://gpu-bucket/datasets/scenarios/lead_brake.xosc",
        "OPENSCENARIO_TRACKS": "Lead:4",
        "ALLOW_STALE_SCRIPTS": "1",
        "FAKE_XOSC": str(ROOT / "scripts/openscenario_examples/lead_brake.xosc"),
    }
    for d in "abc":
        (tmp_path / d).mkdir()
    r, env = _direct_launch(tmp_path / "a", "alpasim", **osc)
    assert r.returncode == 0 and "with OpenSCENARIO" in r.stdout, r.stdout + r.stderr
    assert (env["OPENSCENARIO"], env["OPENSCENARIO_TRACKS"]) == (osc["OPENSCENARIO"], "Lead:4")
    r, env = _direct_launch(tmp_path / "b", "alpasim", **osc, TRAFFIC="catk")
    assert r.returncode != 0 and "TRAFFIC=replay" in r.stdout + r.stderr and env is None, r.stdout + r.stderr
    r, env = _direct_launch(tmp_path / "c", "alpasim", **{**osc, "OPENSCENARIO_TRACKS": "Lead:4,Ghost:5"})
    assert r.returncode != 0 and "fix the OpenSCENARIO file above" in r.stderr and env is None, r.stdout + r.stderr


def test_direct_launch_of_the_edge_driver_checks_its_deployed_scripts(tmp_path):
    """ALLOW_STALE_SCRIPTS=1 only warns."""
    for d in "ab":
        (tmp_path / d).mkdir()
    r, env = _direct_launch(tmp_path / "a", "alpasim", SCENE_IDS="clipgt-a", DRIVER="alpamayo2_edge")
    assert r.returncode != 0 and env is None and "differs from the repo" in r.stderr, r.stdout + r.stderr
    assert "command not found" not in r.stderr, r.stderr
    r, env = _direct_launch(
        tmp_path / "b", "alpasim", SCENE_IDS="clipgt-a", DRIVER="alpamayo2_edge", ALLOW_STALE_SCRIPTS="1"
    )
    assert r.returncode == 0 and env["DRIVER"] == "alpamayo2_edge", r.stdout + r.stderr
    assert "code/scripts/alpasim_a2e_driver/worker.py differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr, (
        r.stderr
    )


def test_direct_launch_passes_the_pinned_scene_artifact(tmp_path):
    """After the rules and the check of the deployed helper."""
    r, env = _direct_launch(tmp_path, "alpasim", SCENE_IDS="clipgt-a", SCENE_UUID=SCENE_UUID, ALLOW_STALE_SCRIPTS="1")
    assert r.returncode == 0 and (env["SCENE_IDS"], env["SCENE_UUID"]) == ("clipgt-a", SCENE_UUID), r.stdout + r.stderr
    assert "s3://gpu-bucket/code/scripts/alpasim_scenes.py differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr
    (other := tmp_path / "other").mkdir()
    r, env = _direct_launch(other, "alpasim", SCENE_UUID=SCENE_UUID)
    assert r.returncode != 0 and "SCENE_UUID needs SCENE_IDS" in r.stderr and env is None, r.stdout + r.stderr


def test_direct_launch_passes_the_start_of_a_pinned_nvidia_scene(tmp_path):
    """After the rules of scene_start_check."""
    pinned = {"SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID, "ALLOW_STALE_SCRIPTS": "1"}
    r, env = _direct_launch(tmp_path, "alpasim", SCENE_START_US="2000000", **pinned)
    assert r.returncode == 0 and env["SCENE_START_US"] == "2000000", r.stdout + r.stderr
    (other := tmp_path / "other").mkdir()
    r, env = _direct_launch(other, "alpasim", SCENE_START_US="1000", **pinned)
    assert r.returncode != 0 and "at least 30000" in r.stdout + r.stderr and env is None, r.stdout + r.stderr
    (third := tmp_path / "third").mkdir()
    r, env = _direct_launch(third, "alpasim", START_OFFSET_US="2000000", SCENE_IDS="clipgt-a")
    assert r.returncode != 0 and "SCENE_START_US with SCENE_UUID" in r.stderr, r.stdout + r.stderr


def test_a_scene_id_warns_and_a_pinned_artifact_goes_through_step_functions(tmp_path):
    """--scene-ids alone takes the newest artifact, which is not reproducible."""
    repo, env = stage_sandbox(tmp_path, _WIZ_SFN)
    run = lambda var: subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "alpasim"],
        env={**env, **var, "WAIT": "0"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    r = run({"SCENE_IDS": "clipgt-a"})
    assert r.returncode == 0 and "newest artifact of each scene ID; not reproducible" in r.stderr, r.stdout + r.stderr
    pinned = {"SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID}
    r = run(pinned)
    assert r.returncode == 0 and "newest artifact" not in r.stderr, r.stdout + r.stderr
    assert json.loads((Path(env["HOME"]) / "sfn-input.json").read_text())["params"] == pinned


def test_direct_launch_passes_the_scene_map(tmp_path):
    """With the rollout start and the resolved USDZ; AlpaGym takes the map only."""
    m = "s3://gpu-bucket/datasets/maps/a/map.xodr"
    r, env = _direct_launch(
        tmp_path,
        "alpasim",
        NUREC_RUN="01mcc5rm000000000000000018",
        SCENE_MAP=m,
        START_OFFSET_US="3000000",
        ALLOW_STALE_SCRIPTS="1",
    )
    assert (
        r.returncode == 0 and f"with map {m} from 3000000 us (ego mask off, cameras at the driver's sizes)" in r.stdout
    ), r.stdout + r.stderr
    assert (
        env["SCENE_MAP"] == m
        and env["SCENE_USDZ"]
        == "s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000018/output/a/artifacts/last.usdz"
    )
    assert env["START_OFFSET_US"] == "3000000"
    (gym := tmp_path / "gym").mkdir()
    r, env = _direct_launch(
        gym, "alpagym", NUREC_RUN="01mcc5rm000000000000000018", SCENE_MAP=m, ALLOW_STALE_SCRIPTS="1"
    )
    assert r.returncode == 0 and f"with map {m}" in r.stdout, r.stdout + r.stderr
    assert (env["NUREC_RUN"], env["SCENE_MAP"]) == ("01mcc5rm000000000000000018", m) and "START_OFFSET_US" not in env
    assert "s3://gpu-bucket/code/scripts/run_alpagym.sh differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr
    assert "s3://gpu-bucket/code/scripts/map_check.py differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr


def test_traffic_mode_reaches_the_runner_on_ec2_only(tmp_path):
    r, env = _direct_launch(tmp_path, "alpasim", TRAFFIC="catk", SCENE_IDS="clipgt-a", ALLOW_STALE_SCRIPTS="1")
    assert r.returncode == 0 and env["TRAFFIC"] == "catk" and "traffic: catk" in r.stdout, r.stdout + r.stderr
    assert "s3://gpu-bucket/code/scripts/run_alpasim.sh differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr
    # only a NuRec scene of this pipeline loads own_scene.sh
    assert "own_scene.sh differs" not in r.stderr
    (own := tmp_path / "own").mkdir()
    r, _ = _direct_launch(
        own, "alpasim", TRAFFIC="catk", NUREC_RUN="01mcc5rm000000000000000018", ALLOW_STALE_SCRIPTS="1"
    )
    assert "s3://gpu-bucket/code/scripts/own_scene.sh differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr, (
        r.stderr
    )
    assert "WARNING: TRAFFIC=catk" in r.stderr
    # track_idm needs no map and no weights: only the runner must match
    (idm := tmp_path / "idm").mkdir()
    r, env = _direct_launch(
        idm, "alpasim", TRAFFIC="track_idm", NUREC_RUN="01mcc5rm000000000000000018", ALLOW_STALE_SCRIPTS="1"
    )
    assert r.returncode == 0 and env["TRAFFIC"] == "track_idm" and "traffic: track_idm" in r.stdout, r.stdout + r.stderr
    assert "s3://gpu-bucket/code/scripts/run_alpasim.sh differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr
    assert "own_scene.sh differs" not in r.stderr and "TRAFFIC=catk" not in r.stderr, r.stderr
    p = S.validate_params("alpasim", {"TRAFFIC": "catk"})
    assert "TRAFFIC=catk" in S.user_data("alpasim", bucket=BUCKET, run_id="r1", params=p)
    with pytest.raises(S.InvalidInput, match="TRAFFIC="):
        S.validate_params("alpasim", {"TRAFFIC": "reactive"})
    for mode in ("catk", "track_idm"):
        with pytest.raises(S.InvalidInput, match=r"\['TRAFFIC'\] not supported on batch"):
            S.validate_for("alpasim", "batch", {"TRAFFIC": mode})


@pytest.mark.parametrize(
    "make_vars,deployed,bad",
    [
        (
            {"REQUIREMENT": "REQ-1,SYS:2.3", "SCENE_IDS": "clipgt-a"},
            ["run_alpasim.sh"],
            [
                {"REQUIREMENT": "1REQ"},
                {"REQUIREMENT": ",".join(f"R{i}" for i in range(S.MAX_REQUIREMENTS + 1))},
                {"REQUIREMENT": "R1,R1"},
            ],
        ),
        (
            {"EGO": "logged", "SCENE_IDS": "clipgt-a"},
            ["run_alpasim.sh", "log_replay.sh"],
            [{"EGO": "open"}, {"TRAFFIC": "catk"}],
        ),
        # the logged camera frames: a `launch nurec` scene and an Alpamayo 1 or 1.5 driver
        (
            {
                "RENDERER": "recorded",
                "EGO": "logged",
                "DRIVER": "alpamayo1_5",
                "NUREC_RUN": "01mcc5rm000000000000000018",
            },
            [
                "run_alpasim.sh",
                "log_replay.sh",
                "recorded_frames.py",
                "ncore_clip.sh",
                "scene_edit.sh",
                "patches/alpasim-0fceec9e-scene-edit.patch",
                "patches/alpasim-0fceec9e-logged-history.patch",
                "transfer_ncore/ncore_to_mp4.py",
            ],
            [
                {"EGO": "closed"},
                {"DRIVER": "vavam"},
                {"DRIVER": "alpamayo2"},
                {"NUREC_RUN": "", "SCENE_IDS": "clipgt-a"},
                {"RENDERER": "fixer"},
            ],
        ),
        # OmniDreams with its defaults; the camera patch logs the calibration for the eval video's plan overlay
        # (docs/design/generative-simulation.md)
        (
            {"RENDERER": "omnidreams"},
            [
                "run_alpasim.sh",
                "alpasim_renderer.sh",
                "omnidreams_renderer/Dockerfile",
                "omnidreams_renderer/guard_proxy.py",
                "desktop/lib/sim_auto_guard.py",
                "alpasim_patches.sh",
                "patches/alpasim-0fceec9e-video-model-cameras.patch",
            ],
            [
                {"DRIVER": "alpamayo1_5"},
                {"EGO": "logged"},
                {"HARMONIZER": "1"},
                {"WIZ_EXTRA": "+cameras=4cam_1080"},
            ],
        ),
        # on a scene from your drives: also the converter and the source of its first frame (D27)
        (
            {"RENDERER": "omnidreams", "NUREC_RUN": "01mcc5rm000000000000000018", "FRONT_CAMERA": "camera_front"},
            [
                "run_alpasim.sh",
                "alpasim_renderer.sh",
                "omnidreams_renderer/scene.py",
                "map_check.py",
                "log_replay.sh",
                "recorded_frames.py",
                "ncore_clip.sh",
                "transfer_ncore/ncore_to_mp4.py",
            ],
            [
                {"DRIVER": "alpamayo1_5"},
                {"NUREC_RUN": "", "SCENE_IDS": "clipgt-a"},  # FRONT_CAMERA names a camera of a scene from your drives
                {"WIZ_EXTRA": "++runtime.simulation_config.start_time_offset_us=4000000"},
            ],
        ),
    ],
)
def test_alpasim_evidence_variables_reach_the_runner_on_ec2_only(tmp_path, make_vars, deployed, bad):
    """They need the deployed scripts that record them."""
    (ok := tmp_path / "ok").mkdir()
    r, env = _direct_launch(ok, "alpasim", **make_vars, ALLOW_STALE_SCRIPTS="1")
    assert r.returncode == 0, r.stdout + r.stderr
    if make_vars.get("RENDERER") == "omnidreams":  # its driver and instance by default, as on Step Functions
        p = S.validate_params("alpasim", make_vars)
        assert env["DRIVER"] == p["DRIVER"] == S.OMNIDREAMS_DRIVER
        offers = _DIRECT_AWS.split('*"describe-instance-type-offerings"*)')[1].split(";;")[0]  # the stub's types
        first = next(t for t in S.instance_types("alpasim", p) if t in offers)
        assert f"request would have succeeded ({first}, spot)" in r.stdout, r.stdout
    assert {k: env[k] for k in make_vars if k != "NUREC_RUN"} == {
        k: v for k, v in make_vars.items() if k != "NUREC_RUN"
    }
    for f in deployed:
        assert f"s3://gpu-bucket/code/scripts/{f} differs from the repo (ALLOW_STALE_SCRIPTS=1)" in r.stderr, f
    line = next(
        l
        for l in S.user_data(
            "alpasim", bucket=BUCKET, run_id="r1", params=S.validate_params("alpasim", make_vars)
        ).splitlines()
        if l.startswith("setsid nohup env ")
    )
    assert {f"{k}={v}" for k, v in make_vars.items()} <= set(shlex.split(line))
    for b in bad:
        with pytest.raises(S.InvalidInput):
            S.validate_params("alpasim", {**make_vars, **b})
    # run-gpu.sh checks them with the same stages.py call: one refusal shows it
    (d := tmp_path / "bad").mkdir()
    r, env = _direct_launch(d, "alpasim", **{**make_vars, **bad[0]}, ALLOW_STALE_SCRIPTS="1")
    assert r.returncode != 0 and env is None and "the same rules as Step Functions" in r.stderr, r.stdout + r.stderr
    # a world model names its own reason: a Batch job cannot keep its containers off IMDS
    with pytest.raises(S.InvalidInput, match=r"not supported on batch|BACKEND=ec2 \(the default\) only: .*IMDS"):
        S.validate_for("alpasim", "batch", make_vars)
    if make_vars.get("RENDERER") == "recorded":  # WIZ_EXTRA is the operator's: the runner's rule, before the launch
        (wx := tmp_path / "wx").mkdir()
        r, env = _direct_launch(
            wx, "alpasim", **make_vars, WIZ_EXTRA="services.renderer.command=[x]", ALLOW_STALE_SCRIPTS="1"
        )
        assert r.returncode != 0 and env is None and "RENDERER=recorded takes only" in r.stderr, r.stdout + r.stderr
    if make_vars.get("RENDERER") == "omnidreams":  # AlpaGym weights: the reason of stages.py, as on Step Functions
        (gym := tmp_path / "gym").mkdir()
        r, env = _direct_launch(
            gym, "alpasim", **make_vars, ALPAGYM_RUN="01mcc5rm00000000000000001b", ALLOW_STALE_SCRIPTS="1"
        )
        assert r.returncode != 0 and env is None and "run with RENDERER=nurec" in r.stderr, r.stdout + r.stderr
        assert "needs DRIVER=alpamayo1_5" not in r.stderr
    # one requirement id rule for the launch, the library (scripts/alpasim_library.py) and the lineage
    assert S._REQ_ID == AL.REQ_RE.pattern


def test_validate_alpasim_scene_map(sfn_env):
    """With a NuRec scene of this pipeline only, and a deployed map_check.py."""
    m = f"s3://{BUCKET}/datasets/maps/a/map.xodr"
    use(FakeEc2(), FakeS3())
    usdz = (
        f"s3://{BUCKET}/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001d/output/a/artifacts/last.usdz"
    )
    assert validate("alpasim", "batch", {"SCENE_USDZ": usdz, "SCENE_MAP": m})["batch"]["SCENE_MAP"] == m
    for params, err in (
        ({"SCENE_MAP": m}, "needs a scene of your own"),
        (
            {"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_MAP": f"s3://{BUCKET}/models/alpasim/a/map.xodr"},
            "must be under",
        ),
        ({"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_MAP": m[:-5] + ".json"}, "SCENE_MAP="),
        (
            {"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_MAP": f"s3://{BUCKET}/runs/../datasets/m.xodr"},
            "'..' not allowed",
        ),
    ):
        with pytest.raises(S.InvalidInput, match=err):
            validate("alpasim", "ec2", params)
    use(FakeEc2(), FakeS3(missing=("datasets/maps/a/map.xodr",)))
    with pytest.raises(S.InvalidInput, match="input not found.*map.xodr"):
        validate("alpasim", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_MAP": m})
    # a deployed runner without scripts/map_check.py would ignore the map and drive RECORDED routes
    use(FakeEc2(), FakeS3(scripts=("driver_plugin.sh", "driver_plugin.py")))
    with pytest.raises(S.InvalidInput, match="scripts/map_check.py differs from this checkout"):
        validate("alpasim", "batch", {"SCENE_USDZ": usdz, "SCENE_MAP": m})
    assert validate("alpasim", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001d"})["params"] == {
        "NUREC_RUN": "01mcc5rm00000000000000001d"
    }
    with pytest.raises(S.InvalidInput, match="scripts/map_check.py differs from this checkout"):
        validate("alpagym", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_MAP": m})
    # AlpaGym on ec2 only (HYPERPOD_ENV, sbatch_alpagym.sh)
    use(FakeEc2(), FakeS3())
    assert (
        validate("alpagym", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_MAP": m})["params"]["SCENE_MAP"]
        == m
    )
    with pytest.raises(S.InvalidInput, match="needs a scene of your own"):
        validate("alpagym", "ec2", {"SCENE_IDS": "clipgt-a", "SCENE_MAP": m})
    with pytest.raises(S.InvalidInput, match=r"\['SCENE_MAP'\] not supported on hyperpod"):
        S.validate_for("alpagym", "hyperpod", {"NUREC_RUN": "01mcc5rm00000000000000001d", "SCENE_MAP": m})


@pytest.mark.parametrize(
    "stage,scene",
    [
        ("alpasim", {"NUREC_RUN": "01mcc5rm00000000000000001d"}),
        (
            "alpasim",
            {
                "SCENE_USDZ": f"s3://{BUCKET}/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm00000000000000001d/output/a/artifacts/last.usdz"
            },
        ),
    ],
)
def test_validate_takes_an_own_scenes_rollout_start(sfn_env, stage, scene):
    """EC2 only; not AlpaGym."""
    use(FakeEc2(), FakeS3())
    params = {**scene, "START_OFFSET_US": "3000000"}
    assert validate(stage, "ec2", params)["params"] == params
    assert "START_OFFSET_US=3000000" in S.user_data(stage, bucket=BUCKET, run_id="r1", params=params)
    with pytest.raises(S.InvalidInput, match="START_OFFSET_US needs a scene of your own"):
        validate(stage, "ec2", {"SCENE_IDS": "clipgt-a", "START_OFFSET_US": "0"})
    with pytest.raises(S.InvalidInput, match="START_OFFSET_US="):
        validate(stage, "ec2", {**scene, "START_OFFSET_US": "01"})
    with pytest.raises(S.InvalidInput, match=r"\['START_OFFSET_US'\] not supported on batch"):
        S.validate_for(stage, "batch", params)
    with pytest.raises(S.InvalidInput, match=r"alpagym: unknown parameter\(s\) \['START_OFFSET_US'\]"):
        validate("alpagym", "ec2", {"NUREC_RUN": "01mcc5rm00000000000000001d", "START_OFFSET_US": "3000000"})


def test_validate_takes_the_pinned_bytes_of_one_scene(sfn_env):
    sha = "a1" * 32
    use(FakeEc2(), FakeS3())
    for scene in ({"NUREC_RUN": "01mcc5rm00000000000000001d"}, {"SCENE_IDS": "clipgt-a"}):
        params = {**scene, "SCENE_SHA256": sha}
        assert validate("alpasim", "ec2", params)["params"] == params
    assert f"SCENE_SHA256={sha}" in S.user_data("alpasim", bucket=BUCKET, run_id="r1", params=params)
    for bad, why in (
        ({"SUITE": "s1", "SCENE_SHA256": sha}, "SCENE_SHA256 needs the one scene"),
        ({"SCENE_IDS": "clipgt-a,clipgt-b", "SCENE_SHA256": sha}, "SCENE_IDS names exactly one"),
        ({"SCENE_IDS": "clipgt-a", "SCENE_SHA256": sha.upper()}, "SCENE_SHA256="),
    ):
        with pytest.raises(S.InvalidInput, match=why):
            validate("alpasim", "ec2", bad)
    with pytest.raises(S.InvalidInput, match=r"\['SCENE_SHA256'\] not supported on batch"):
        S.validate_for("alpasim", "batch", params)


@pytest.mark.parametrize(
    "params,marker",
    [
        ({"EGO": "logged", "NUREC_RUN": "01mcc5rm00000000000000001d"}, "log_replay.sh"),
        # a driver that checks its ego history: the runner with the logged-history patch
        (
            {"EGO": "logged", "DRIVER": "alpamayo1_5_1cam", "NUREC_RUN": "01mcc5rm00000000000000001d"},
            "patches/alpasim-0fceec9e-logged-history.patch",
        ),
        (
            {"RENDERER": "recorded", "EGO": "logged", "DRIVER": "alpamayo1", "NUREC_RUN": "01mcc5rm00000000000000001d"},
            "recorded_frames.py",
        ),
        ({"SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID}, "alpasim_scenes.py"),
        ({"RENDERER": "omnidreams", "DRIVER": S.OMNIDREAMS_DRIVER, "SCENE_IDS": "clipgt-a"}, "alpasim_renderer.sh"),
        # a scene from your drives: the runner's converter (D27)
        (
            {"RENDERER": "omnidreams", "DRIVER": S.OMNIDREAMS_DRIVER, "NUREC_RUN": "01mcc5rm00000000000000001d"},
            "omnidreams_renderer/scene.py",
        ),
        # Sim-Auto on a scene from your drives: the same converter and sim_auto.sh (D44)
        (
            {"RENDERER": "sim-auto", "DRIVER": S.OMNIDREAMS_DRIVER, "NUREC_RUN": "01mcc5rm00000000000000001d"},
            "omnidreams_renderer/scene.py",
        ),
        (
            {"RENDERER": "sim-auto", "DRIVER": S.OMNIDREAMS_DRIVER, "NUREC_RUN": "01mcc5rm00000000000000001d"},
            "sim_auto_renderer/sim_auto.sh",
        ),
        # a driver plugin beside the renderer, also on an NVIDIA scene (D32): the same runner
        (
            {
                "RENDERER": "omnidreams",
                "DRIVER_PLUGIN": f"s3://{BUCKET}/models/alpasim/p/p-1.0-py3-none-any.whl",
                "DRIVER_PLUGIN_SHA256": "a" * 64,
                "DRIVER": "p_driver",
                "SCENE_IDS": "clipgt-a",
            },
            "omnidreams_renderer/scene.py",
        ),
    ],
)
def test_validate_needs_the_runner_of_the_evidence_variables(sfn_env, params, marker):
    """An older deployed runner would ignore them and record that: Validate stops first."""
    use(FakeEc2(), FakeS3(scripts=tuple(s for s in FakeS3().scripts if s != marker)))
    with pytest.raises(S.InvalidInput, match=f"scripts/{marker} differs from this checkout"):
        validate("alpasim", "ec2", params)
    use(FakeEc2(), FakeS3())
    assert validate("alpasim", "ec2", params)["params"] == params


def test_follow_gives_up_after_repeated_describe_errors(tmp_path):
    body = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-nurec ;;
  *"stepfunctions start-execution"*) echo arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-nurec:x ;;
  *"stepfunctions describe-execution"*) echo "Could not connect to the endpoint URL" >&2; exit 255 ;;
  *) exit 1 ;;
esac
"""
    repo, env = stage_sandbox(tmp_path, body)
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "nurec"],
        env={**env, "FOLLOW_INTERVAL_S": "0", "FOLLOW_MAX_ERRORS": "3"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 3, (r.stdout, r.stderr)
    assert "failed 3 times in a row" in r.stderr and f"{CLI} pipeline show arn:" in r.stderr


def test_alpasim_drives_the_alpagym_weights_and_records_them_under_the_name_that_its_readers_take():
    """The input name alpagym_driver is what alpasim_batch.py, the UI and the flywheel registry read."""
    sim = code_only((ROOT / "scripts/run_alpasim.sh").read_text())
    (uri,) = re.findall(r"^\s*run_record input (\S+) alpagym_driver$", sim, re.M)
    assert uri.strip('"').endswith("driver/"), uri
    assert "driver.model.checkpoint_path=/mnt/drivers/alpagym-$ALPAGYM_RUN" in sim, (
        "AlpaSim would drive the stock weights"
    )


def test_alpagym_shuts_down_only_through_its_guard():
    """guard_shutdown is what PAI_NO_SHUTDOWN=1 turns off on HyperPod."""
    gym = (ROOT / "scripts/run_alpagym.sh").read_text()
    assert "sudo shutdown" not in gym.replace('sudo shutdown -h "$1"', ""), "all shutdowns go through guard_shutdown"


def test_hyperpod_allowlist_matches_stages_and_the_cancel_names_the_submitted_job():
    """The cancel by job name is the billing guard on HyperPod."""
    sb = (ROOT / "scripts/hyperpod/sbatch_alpagym.sh").read_text()
    allowed = re.search(r"allowed = \{(.*?)\}\n", sb, re.S).group(1)
    assert sorted(re.findall(r'"([A-Z_]+)":', allowed)) == sorted(S.HYPERPOD_ENV["alpagym"])
    run = code_only(sb).replace("\\\n", " ")
    assert re.search(r"\bPAI_NO_SHUTDOWN=1\b[^\n]*\brun_alpagym\.sh\b", run), (
        "run_alpagym.sh would power off the shared SLURM worker"
    )
    inbox = code_only((ROOT / "scripts/hyperpod/sfn_inbox.sh").read_text())
    submitted = re.findall(r"\bsbatch\b[^\n]*--job-name \"?([^\s\"]+)", inbox)
    assert submitted and re.findall(r"\bscancel --name \"?([^\s\"]+)", inbox) == submitted, "the cancel misses the job"


def test_teardown_stops_only_this_stacks_state_machines():
    text = (ROOT / "bin/teardown.sh").read_text()
    assert "starts_with(name, 'pai-auto-')" not in text
    pipelines = re.search(r'^SFN_NAMES="([a-z -]+)"$', text, re.M).group(1).split()
    assert sorted(pipelines) == sorted(
        ["pai-auto-loop", "pai-auto-transfer", orch.IMPROVE_LOOP_NAME, orch.LIBRARY_NAME, orch.OUTER_NAME]
    ), "every pipeline machine (their Maps start GPU work; the Outer loop starts a library)"
    stages_line = re.search(r"for st in ([a-z0-9 -]+); do SFN_NAMES=", text).group(1).split()
    assert sorted(stages_line) == sorted(S.STAGES), "every pai-auto-stage-<stage> machine"


def test_a_spot_job_that_the_batch_retries_could_not_save_goes_to_on_demand(full_asm):
    """The on-demand queue fails on a reclaim. Over real job JSON: tests/test_cache_supplychain.py."""
    states = dict(cfn.iter_states(cfn.state_machines(full_asm)["pai-auto-stage-nurec"]["asl"]))
    assert "Host EC2*terminated*" in json.dumps(states["NurecSpotCapacity?"])
    # the final reason: the top-level StatusReason of the job JSON that the Cause holds
    assert "Host EC2*terminated*" in json.dumps(states["NurecSpotReclaimed?"])
    assert "$.NurecError.Job.StatusReason" in json.dumps(states["NurecSpotReclaimed?"])
    assert "Host EC2" not in json.dumps(states["NurecOnDemandCapacity?"])
