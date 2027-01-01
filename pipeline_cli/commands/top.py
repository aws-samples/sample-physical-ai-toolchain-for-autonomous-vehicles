"""Top-level commands: the read-only account checks (lib/checks.py).

Their exit codes pass through: 0 no FAIL, 10 everything skipped, 4 a FAIL, 2 a precondition missing."""

import click

from pipeline_cli.core import kinds, runner
from pipeline_cli.core.env import Env
from pipeline_cli.core.kinds import READ, command
from pipeline_cli.lib.checks import SCRIPTS
from pipeline_cli.lib.infra import region_words


@command(kind=READ)
def setup(env: Env) -> int:
    """The first-time setup, feature by feature (reads only).

    What is done, what is missing and the next commands to copy; it starts nothing."""
    return runner.run([SCRIPTS["setup"]], {}, env)


@command(kind=READ)
def preflight(env: Env) -> int:
    """Read-only checks before a deploy or a launch.

    Tools, credentials, bootstrap, quotas, secrets (never their values), licences with this shell's HF_TOKEN, an
    attached VPC, the buckets that pai.toml brings (a warning while a brought restricted bucket lacks the read
    denies), pai.toml itself (missing or wrong) and its gates against the deployed stacks, and after
    PhysicalAiAutoBase the egress and the tokens from the GPU subnets."""
    return runner.run([SCRIPTS["preflight"]], {}, env)


@command(kind=READ)
@click.option(
    "--regions",
    "REGIONS",
    type=region_words,
    metavar="R,R",
    help="The regions to list [default: --region and --src-region].",
)
def status(env: Env, **_) -> int:
    """What is deployed and what is billing, per region (reads only).

    Stacks, running instances, Batch jobs, NAT gateways and the resources with a standing cost (those are WARN, not
    FAIL)."""
    return runner.run([SCRIPTS["status"]], kinds.given(), env)


@command(kind=READ)
def smoke(env: Env) -> int:
    """Post-deploy checks of the deployed stacks (reads only; no GPU starts).

    A stack that is not deployed is SKIP."""
    return runner.run([SCRIPTS["smoke"]], {}, env)


COMMANDS = (setup, preflight, status, smoke)
