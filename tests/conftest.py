"""Shared fixtures. Every test runs without the checkout's settings (.env, pai.toml, cdk.json) and offline."""

import functools
import ipaddress
import json
import os
import shutil
import signal
import socket
import sys

import cfn
import pytest

# `import stacks` from any working directory
sys.path.insert(0, str(cfn.REPO_ROOT))
# A test that wants a .env, a pai.toml or a cdk.json names its own.
os.environ["DOTENV"] = "/dev/null"
# An unreadable cdk.json is no context. Drop what a CLI above this run passed on (`pai dev test`).
os.environ["PAI_CONFIG"] = "/dev/null"
os.environ["PAI_CDK_JSON"] = "/dev/null"
for _k in ("PAI_CONTEXT_JSON", "PAI_CONFIG_ERROR"):
    os.environ.pop(_k, None)
# Drop the shell's opt-out of the stack descriptions (README.md).
os.environ.pop("PAI_SOLUTION_ADOPTION_METRICS", None)
# no `pai ui` disk cache in the user's home
os.environ["PAI_UI_DISK_CACHE"] = "0"
# the default video cache size, not the shell's
os.environ.pop("PAI_UI_VIDEO_CACHE_MB", None)
# no launcher reads a clip folder on huggingface.co (bin/lib/hf_clips.sh)
os.environ["PAI_CLIP_CHECK"] = "0"
# Under `nohup ... &` every child ignores Ctrl-C: bash cannot trap a signal that it inherits as ignored. The Ctrl-C
# tests of the launchers need the default.
if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)


# A connection off this machine fails at once. Child processes and name lookups are not covered. NO_PROXY=* (both
# cases: urllib prefers the lower one) stops a local proxy from fetching a remote host for a test.
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"


def _loopback_only(connect):
    def guarded(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            try:
                local = ipaddress.ip_address(address[0]).is_loopback
            except ValueError:
                local = address[0] == "localhost"
            if not local:
                raise OSError(f"offline tests: no connection to {address[0]} (tests/conftest.py)")
        return connect(sock, address)

    return guarded


socket.socket.connect = _loopback_only(socket.socket.connect)
socket.socket.connect_ex = _loopback_only(socket.socket.connect_ex)

import sfn_fakes  # noqa: E402

from stacks.constants import APPLICATION  # noqa: E402
from stacks.sfn_runner import handler as H  # noqa: E402
from stacks.sfn_runner import stages as S  # noqa: E402


def pytest_configure(config):
    """The controller makes the run's synth cache and deletes it at the end."""
    if hasattr(config, "workerinput"):
        return  # an xdist worker
    cache = cfn.open_run_cache()
    if cache is not None:  # None: a nested run, the outer run owns the cache
        config.add_cleanup(functools.partial(shutil.rmtree, cache, ignore_errors=True))


@pytest.fixture(scope="session")
def default_asm() -> cfn.Assembly:
    """The deploy set with no -c gate."""
    return cfn.synth()


@pytest.fixture(scope="session")
def full_asm() -> cfn.Assembly:
    """Every stack (cfn.ALL_FLAGS)."""
    return cfn.synth(cfn.ALL_FLAGS)


@pytest.fixture
def sfn_env(monkeypatch):
    """The runner Lambda's environment with fake EC2 and S3 clients."""
    arn = f"arn:aws:secretsmanager:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:secret:ngc"
    for k, v in {
        "BUCKET": sfn_fakes.BUCKET,
        "SECRET_ARN": arn,
        "SUBNET_IDS": "subnet-c,subnet-a,subnet-b",
        "MAX_RUNNING": "4",
        "PROJECT_TAG": "pai-auto",
        "HYPERPOD": "0",
        "CATALOG_BUCKET": "lake",
        "CATALOG_REGION": "us-east-2",
        "COST_TAGS": json.dumps({"Application": APPLICATION, "Environment": "staging", "CostCenter": "cc-9"}),
        **{S.lt_env(s): f"lt-{s}" for s in S.STAGES},
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("LAKE_BUCKET", raising=False)
    sfn_fakes.use(sfn_fakes.FakeEc2())  # never a real boto3 client
    yield
    H._clients.clear()


@pytest.fixture
def no_aws(monkeypatch):
    """No credentials, config or instance metadata: an unstubbed AWS call cannot reach AWS."""
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    for k in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        monkeypatch.setenv(k, os.devnull)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.fixture
def cli_calls(monkeypatch):
    """The CLI with a fake runner: it records each run, exec and UI serve (argv ["serve"]) as {"argv", "options",
    "region"}. Nothing starts or listens."""
    from pipeline_cli.core import runner
    from pipeline_cli.ui import server as ui_server

    seen = []

    def record(argv, options=None, env=None, **_):
        seen.append({"argv": list(argv), "options": dict(options or {}), "region": env.region if env else None})
        return 0

    monkeypatch.setattr(runner, "run", record)
    monkeypatch.setattr(runner, "exec_", record)
    monkeypatch.setattr(ui_server, "serve", lambda env, **kw: record(["serve"], kw, env))
    return seen


from ui_fixtures import desktop_aws, fake, server  # noqa: E402,F401  (the pipeline UI test files use them)
