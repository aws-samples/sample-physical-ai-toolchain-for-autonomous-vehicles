"""The CLI's infra and secrets commands with a botocore Stubber or a fake aws CLI."""

import os
import subprocess

import pytest
from botocore.stub import Stubber
from click.testing import CliRunner

import cfn
from helpers import fake_aws_env, run_python
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import env, repo

VPC = cfn.ATTACH_CONTEXT["vpcId"]
SUBNETS = [p.split(":")[0] for p in cfn.ATTACH_CONTEXT["vpcPrivateSubnets"].split(",")]


# --- T5: infra network-context -----------------------------------------------------------------------------------
def test_network_context_prints_the_pai_toml_lines_from_one_ec2_read(no_aws, monkeypatch):
    """The lines are in AZ order."""
    session = core_aws.session(env.Env("us-east-2", "us-east-2", None))
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: session)
    given = [SUBNETS[1], SUBNETS[0]]
    with Stubber(session.client("ec2")) as stub:
        stub.add_response(
            "describe_subnets",
            {
                "Subnets": [
                    {"SubnetId": SUBNETS[1], "AvailabilityZone": "us-east-2b"},
                    {"SubnetId": SUBNETS[0], "AvailabilityZone": "us-east-2a"},
                ]
            },
            {"Filters": [{"Name": "vpc-id", "Values": [VPC]}, {"Name": "subnet-id", "Values": given}]},
        )
        r = CliRunner().invoke(
            cli.root,
            ["infra", "network-context", "--vpc-id", VPC, "--subnets", ",".join(given), "--region", "us-east-2"],
        )
        stub.assert_no_pending_responses()
    assert r.exit_code == 0, r.output
    assert r.stdout.splitlines() == [
        "[network]",
        f'vpc_id = "{VPC}"',
        f'private_subnets = ["{SUBNETS[0]}:us-east-2a", "{SUBNETS[1]}:us-east-2b"]',
    ]


def test_gpu_bucket_context_prints_one_pai_toml_section_per_stack(no_aws, monkeypatch):
    """No -c line, and a note to merge them: TOML allows each table once."""
    from pipeline_cli.lib import infra as lib_infra

    got = {("artifacts", "bucket"): "pai-auto-artifacts-example", ("artifacts", "key-arn"): "arn:aws:kms:us-west-2:k"}
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: None)
    monkeypatch.setattr(lib_infra.contract, "get", lambda _aws, stack, key: got[(stack, key)])
    r = CliRunner().invoke(cli.root, ["infra", "gpu-bucket-context", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    bucket, key = 'bucket = "pai-auto-artifacts-example"', 'key_arn = "arn:aws:kms:us-west-2:k"'
    blocks = r.stdout.strip().split("\n\n")
    assert blocks == [
        "\n".join(["# PhysicalAiAutoDataLake", "[storage.replica]", "enabled = true", bucket, key]),
        "\n".join(["# PhysicalAiAutoLineage", "[stages.lineage]", "enabled = true", "runs_" + bucket, "runs_" + key]),
        "\n".join(["# PhysicalAiAutoSearchRuntime", "[stages.search-runtime]", "model_" + bucket, "model_" + key]),
    ]
    assert "-c " not in r.stdout and "TOML allows each table once" in r.stderr


# --- T13: secrets set plans without reading a value ----------------------------------------------------------------
ARN = "arn:aws:secretsmanager:us-east-2:123456789012:secret:Example-AbCdEf"


def test_secrets_plan_reads_no_stdin_and_no_value(tmp_path):
    """The dry branch of bin/bootstrap-secrets.sh leaves the stdin offset at 0."""
    calls = tmp_path / "aws.calls"
    environ = fake_aws_env(
        tmp_path,
        f"""\
        echo "$*" >> "{calls}"
        case "$*" in
          *" get-parameter --name /pai-auto/base/"*) echo "{ARN}" ;;
          *" get-parameter "*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
          *"secretsmanager list-secret-version-ids "*) echo 1 ;;
          *) exit 1 ;;
        esac
        """,
    )
    environ |= {"DOTENV": os.devnull, "AWS_CONFIG_FILE": os.devnull, "AWS_SHARED_CREDENTIALS_FILE": os.devnull}
    secrets = tmp_path / "stdin"
    secrets.write_text("hf_SECRETTOKEN\nnvapi-SECRETKEY\n")
    with open(secrets, "rb", buffering=0) as stdin:
        # --skip-hf-check: a broken dry branch still sends no token to the Hugging Face Hub
        r = run_python(
            "-m",
            "pipeline_cli",
            "secrets",
            "set",
            "all",
            "--regions",
            "us-east-2,us-west-2",
            "--skip-hf-check",
            cwd=repo.ROOT,
            env=environ,
            stdin=stdin,
            capture_output=True,
            text=True,
            timeout=60,
        )
        offset = os.lseek(stdin.fileno(), 0, os.SEEK_CUR)
    assert r.returncode == 0, r.stdout + r.stderr
    assert offset == 0
    text = calls.read_text()
    verbs = {
        line.split()[line.split().index(svc) + 1]
        for line in text.splitlines()
        for svc in ("ssm", "secretsmanager")
        if svc in line.split()
    }
    assert verbs == {"get-parameter", "list-secret-version-ids"}, verbs
    assert "--region us-west-2" in text  # --regions reached the script as REGIONS
    assert "SECRET" not in text + r.stdout + r.stderr


# --- D7: the HF token in HfToken and LakeHfToken (docs/design/cache-fill.md) -----------------------------------------
TOKEN = "hf_" + "SECRETTOKEN"  # a fake token, built at run time (tests/AGENTS.md)
LAKE_HF_NAME = "LakeHfToken0F3C9E2A-AbCdEf"
GPU_HF_NAME = "HfToken056A5198-AbCdEf"


def _arn(region: str, name: str) -> str:
    return f"arn:aws:secretsmanager:{region}:123456789012:secret:{name}"


def _secrets_aws(tmp_path, lake: str, lake_versions: int) -> dict:
    """A fake aws: LakeHfToken only in region `lake` ("denied": AccessDenied). put-secret-value appends
    '<secret-id> <stdin>' to aws.secrets."""
    calls, secrets = tmp_path / "aws.calls", tmp_path / "aws.secrets"
    environ = fake_aws_env(
        tmp_path,
        f"""\
        echo "$*" >> "{calls}"
        arg() {{ local prev="" a; for a in "${{@:2}}"; do [ "$prev" = "$1" ] && echo "$a"; prev="$a"; done; }}
        region=$(arg --region "$@")
        nf() {{ echo "An error occurred (ParameterNotFound) when calling the GetParameter operation:" >&2; exit 254; }}
        case "$*" in
          *"get-parameter --name /pai-auto/base/hf-secret-arn "*) echo "{_arn("$region", GPU_HF_NAME)}" ;;
          *"get-parameter --name /pai-auto/lake-cache-fill/hf-secret-arn "*)
            case "{lake}" in
              denied) echo "An error occurred (AccessDeniedException) when calling the GetParameter operation:" >&2
                      exit 254 ;;
              "$region") echo "{_arn("$region", LAKE_HF_NAME)}" ;;
              *) nf ;;
            esac ;;
          *" get-parameter "*) nf ;;
          *"list-secret-version-ids "*LakeHfToken*) echo {lake_versions} ;;
          *"list-secret-version-ids "*) echo 1 ;;
          *"put-secret-value "*) printf '%s %s\\n' "$(arg --secret-id "$@")" "$(cat)" >> "{secrets}"; echo v2 ;;
          *) exit 1 ;;
        esac
        """,
    )
    return environ | {"AWS_CONFIG_FILE": os.devnull, "AWS_SHARED_CREDENTIALS_FILE": os.devnull}


def _bootstrap(tmp_path, *, lake: str = "us-east-1", lake_versions: int = 1, **extra):
    """bin/bootstrap-secrets.sh hf, as `secrets set hf --yes` starts it. Returns (result, aws argv, [(ARN, value)])."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    environ = _secrets_aws(tmp_path, lake, lake_versions)
    r = subprocess.run(
        ["bash", str(repo.ROOT / "bin/bootstrap-secrets.sh"), "hf"],
        input=TOKEN + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        env={**environ, "SKIP_HF_CHECK": "1", **extra},
    )
    calls, secrets = tmp_path / "aws.calls", tmp_path / "aws.secrets"
    written = [tuple(line.split(" ", 1)) for line in secrets.read_text().splitlines()] if secrets.exists() else []
    return r, calls.read_text() if calls.exists() else "", written


@pytest.mark.parametrize(
    "words,listed",
    [
        (
            ["--regions", "us-east-2,us-west-2", "--src-region", "us-east-1"],
            [("us-east-2", GPU_HF_NAME), ("us-west-2", GPU_HF_NAME), ("us-east-1", LAKE_HF_NAME)],
        ),
        (["--region", "us-east-1"], [("us-east-1", GPU_HF_NAME), ("us-east-1", LAKE_HF_NAME)]),
    ],
)
def test_secrets_plan_lists_hftoken_of_each_region_and_lakehftoken_of_the_data_lake_region(tmp_path, words, listed):
    """--src-region defaults to --region. A LakeHfToken with a value needs --overwrite."""

    def plan(*more):
        r = run_python(
            "-m",
            "pipeline_cli",
            "secrets",
            "set",
            "hf",
            *words,
            *more,
            cwd=repo.ROOT,
            env=_secrets_aws(tmp_path / str(len(more)), lake="us-east-1", lake_versions=2),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stdout + r.stderr
        return [line for line in r.stdout.splitlines() if line.startswith("[dry-run] ") and "secret" in line]

    (tmp_path / "0").mkdir()
    (tmp_path / "1").mkdir()
    lake = f"[dry-run] us-east-1: data-lake HF secret {LAKE_HF_NAME} already has a value — a real run needs OVERWRITE=1"
    assert plan() == [f"[dry-run] {r}: would write HF secret {n}" for r, n in listed[:-1]] + [lake]
    assert plan("--overwrite")[-1] == f"[dry-run] us-east-1: would write data-lake HF secret {LAKE_HF_NAME}, overwrite"
    assert not list(tmp_path.glob("*/aws.secrets"))
    assert all("put-secret-value" not in (tmp_path / d / "aws.calls").read_text() for d in ("0", "1"))


def test_secrets_hf_skips_a_data_lake_region_without_the_stack_and_still_writes_hftoken(tmp_path):
    """Without PhysicalAiAutoLakeCacheFill: one line names the deploy and the store again in plan form."""
    cli = repo.cli_name()
    for dry in ("1", "0"):
        r, calls, written = _bootstrap(
            tmp_path / dry, lake="eu-west-1", REGIONS="us-east-2 us-west-2", SRC_REGION="us-east-1", DRY_RUN=dry
        )
        assert r.returncode == 0, r.stdout + r.stderr
        skip = [line for line in r.stdout.splitlines() if "no LakeHfToken" in line]
        assert len(skip) == 1 and skip[0].startswith("[dry-run] us-east-1: " if dry == "1" else "us-east-1: "), skip
        for part in (
            f"{cli} infra deploy PhysicalAiAutoLakeCacheFill --region us-east-1",
            f"{cli} secrets set hf --overwrite --src-region us-east-1",
            "--src-region / SRC_REGION",
            "skipped",
        ):
            assert part in skip[0], (part, skip[0])
        assert "--yes" not in r.stdout + r.stderr
        # one contract read for both phases
        assert calls.count("ssm get-parameter --name /pai-auto/lake-cache-fill/hf-secret-arn ") == 1, calls
        assert "--region us-east-1 ssm get-parameter --name /pai-auto/lake-cache-fill/hf-secret-arn " in calls
        gpu = [(_arn("us-east-2", GPU_HF_NAME), TOKEN), (_arn("us-west-2", GPU_HF_NAME), TOKEN)]
        assert written == ([] if dry == "1" else gpu)


def test_secrets_hf_stops_on_a_lake_read_error_before_any_write(tmp_path):
    """Any lake read error but ParameterNotFound exits 4: no HfToken is written alone."""
    r, calls, written = _bootstrap(tmp_path, lake="denied", REGIONS="us-east-2 us-west-2", SRC_REGION="us-east-1")
    assert r.returncode == 4, r.stdout + r.stderr
    assert "/pai-auto/lake-cache-fill/hf-secret-arn" in r.stderr and "AccessDeniedException" in r.stderr
    assert not written and "put-secret-value" not in calls
    assert TOKEN not in calls + r.stdout + r.stderr


@pytest.mark.parametrize(
    "regions,src", [("us-east-2", "us-east-1"), ("us-east-1", "us-east-1")], ids=["two-regions", "one-region"]
)
def test_secrets_hf_writes_both_secrets_from_stdin_after_every_check(tmp_path, regions, src):
    """Without OVERWRITE=1 a LakeHfToken with a value exits 3. The token never goes in argv or the output."""
    r, calls, written = _bootstrap(tmp_path / "kept", lake=src, lake_versions=2, REGIONS=regions, SRC_REGION=src)
    assert r.returncode == 3, r.stdout + r.stderr
    assert f"{src}: data-lake HF secret {LAKE_HF_NAME} already has a value (OVERWRITE=1 to replace)" in r.stderr
    assert not written and "put-secret-value" not in calls

    r, calls, written = _bootstrap(
        tmp_path / "overwrite", lake=src, lake_versions=2, REGIONS=regions, SRC_REGION=src, OVERWRITE="1"
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert written == [(_arn(regions, GPU_HF_NAME), TOKEN), (_arn(src, LAKE_HF_NAME), TOKEN)]
    lines = calls.splitlines()
    puts = [i for i, line in enumerate(lines) if "put-secret-value" in line]
    lake_check = [i for i, line in enumerate(lines) if "list-secret-version-ids" in line and LAKE_HF_NAME in line]
    assert len(puts) == 2 and lake_check[0] < puts[0], lines  # the LakeHfToken check before any write
    assert all(lines[i].endswith("--secret-string file:///dev/stdin --query VersionId --output text") for i in puts)
    assert f"put-secret-value --region {regions} --secret-id {_arn(regions, GPU_HF_NAME)} " in lines[puts[0]]
    assert f"put-secret-value --region {src} --secret-id {_arn(src, LAKE_HF_NAME)} " in lines[puts[1]]
    assert calls.count("ssm get-parameter --name /pai-auto/lake-cache-fill/hf-secret-arn ") == 1, lines
    assert f"{src}: data-lake HF secret {LAKE_HF_NAME} written (version v2)" in r.stdout
    assert TOKEN not in calls + r.stdout + r.stderr
