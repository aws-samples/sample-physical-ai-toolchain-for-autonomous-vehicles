"""`infra`: the CDK app (synth, diff, deploy, teardown) and the deployment context and account checks."""

import click

from pipeline_cli.core import aws, contract, hints, kinds, runner
from pipeline_cli.core.env import Env
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib.infra import dashboard_url, gpu_bucket_context, network_context

group = click.Group("infra", help="Synth, diff, deploy and tear down the CDK app; context and account checks.")


def _cdk_selection(f):
    """The options of bin/deploy.sh's stack selection."""
    f = click.option(
        "--deps",
        "DEPS",
        is_flag=True,
        default=None,
        help="Also update the stacks the named ones depend on (sends DEPS=1).",
    )(f)
    f = click.option(
        "-c",
        "--context",
        "context",
        multiple=True,
        metavar="KEY=VALUE",
        help="A -c gate for this run only (FLAGS); repeatable. The lasting gates and attach mode's keys "
        "go in pai.toml.",
    )(f)
    return click.argument("stacks", nargs=-1, metavar="[STACK]...")(f)


def _deploy_env(context: tuple[str, ...]) -> dict[str, str]:
    """The given options plus FLAGS from -c. bin/deploy.sh checks each pair. No -c: no FLAGS (pai.toml, cdk.json and
    the default set)."""
    return kinds.given() | ({"FLAGS": " ".join(f"-c {kv}" for kv in context)} if context else {})


# UPPER_CASE options go to the launcher through kinds.given(), so the callbacks take them as **_.
@command(group, kind=READ)
@_cdk_selection
def synth(env: Env, stacks: tuple[str, ...], context: tuple[str, ...], **_) -> int:
    """cdk synth (templates in cdk.out/).

    Every stack, or the named ones, with each one's gate and the gates of the stacks already deployed in
    --region."""
    return runner.run(["bin/deploy.sh", "synth", *stacks], _deploy_env(context), env)


@command(group, kind=READ)
@_cdk_selection
def diff(env: Env, stacks: tuple[str, ...], context: tuple[str, ...], **_) -> int:
    """cdk diff of the same selection as synth (reads the deployed stacks, changes nothing)."""
    return runner.run(["bin/deploy.sh", "diff", *stacks], _deploy_env(context), env)


ALLOW_STANDING_COST = "--allow-standing-cost"


def _standing_cost(text: str) -> str | None:
    """The start's flag that bin/deploy.sh's WARNING line for a standing cost names, else None."""
    return (
        ALLOW_STANDING_COST
        if text.startswith("WARNING: ") and text.endswith(f": its start needs {ALLOW_STANDING_COST}")
        else None
    )


@command(group, kind=RUN)
@_cdk_selection
@click.option(
    ALLOW_STANDING_COST,
    is_flag=True,
    help="Accept the standing cost of a new stack that bills while it exists (Neptune, HyperPod, "
    "MLflow App), or of a gate that adds one to a deployed stack ([tools.flywheel] schedule: the scheduled "
    "Outer loop's GPU runs in PhysicalAiAutoOrchestration) until it is deployed; docs/cost-model.md. "
    "Without it the plan warns and adds it to its start line, and a start refuses. Sends CONFIRM=1, "
    "to the plan as well.",
)
@click.option(
    "--all",
    "all_stacks",
    is_flag=True,
    help="Every stack in one run, without cdk's approval prompt for each stack (--require-approval never: "
    "IAM and security group changes do not stop it; review them first with infra diff). No STACK. "
    "Sends NO_APPROVAL=1.",
)
def deploy(
    env: Env,
    yes: bool,
    stacks: tuple[str, ...],
    context: tuple[str, ...],
    allow_standing_cost: bool,
    all_stacks: bool,
    **_,
) -> int:
    """cdk deploy (the plan without --yes).

    Every stack (no STACK; no -c: the default set) or only the named ones, with each one's gate and the gates of
    the stacks already deployed in --region. After `infra teardown --keep-data`, it makes the other stacks again on
    the kept storage stacks. With PhysicalAiAutoDataLake in the run, the write-once probe follows: a put of
    catalog/runs/_probe.json without If-None-Match must be refused, and an accepted one fails the deploy.

    Without --yes: bin/deploy.sh with PLAN=1, its checks, the cdk commands and the probe; nothing is deployed or
    written. A new stack with a standing cost, or a gate that adds one to a stack ([tools.flywheel] schedule) before
    it is deployed, is a WARNING line, and the start line then carries --allow-standing-cost. Exit codes: 1 a refused
    selection or a failed probe, else cdk's."""
    # The plan gets the acknowledgement too, so it runs with the start's settings.
    ack = {"CONFIRM": "1"} if allow_standing_cost else {}
    if all_stacks:
        if stacks:
            raise click.UsageError("--all deploys every stack: name no STACK")
        ack |= {"NO_APPROVAL": "1"}
    return runner.launch(
        ["bin/deploy.sh", "deploy", *stacks],
        _deploy_env(context) | ack,
        yes=yes,
        env=env,
        dry={"PLAN": "1"},
        plan_adds=_standing_cost,
        terminal=True,  # cdk asks for the approval of an IAM or security group change on a terminal only
    )


CONFIRM_REGION = "--confirm-region"


@command(group, kind=RUN)
@click.option(
    "--keep-data",
    is_flag=True,
    help="Keep the storage stacks (PhysicalAiAutoDataLake, PhysicalAiAutoArtifacts: the buckets, KMS keys and "
    "their SSM contract) and the desktop AMIs.",
)
@click.option(
    CONFIRM_REGION,
    metavar="REGION",
    help="Only with --keep-data: the region of this teardown (--region) in place of the typed region name, for a "
    "script or another place without a terminal. Another region stops the plan and the start before any change.",
)
def teardown(env: Env, yes: bool, keep_data: bool, confirm_region: str | None) -> int:
    """Destroy every stack in --region (the dry run without --yes).

    In docs/teardown.md order, then the retained data unless --keep-data. Without --yes: bin/teardown.sh's dry
    run (read-only calls; what it would stop and delete). With --yes it runs with --execute, in your own terminal:
    it asks you to type a sentence with the account, the region and the date, as it deletes every drive and result.
    With --keep-data it asks for the region name, or takes --confirm-region. Exit codes: 1 usage, aborted or another
    region, 3 a step failed."""
    args = ["--keep-data"] if keep_data else []
    if confirm_region is not None:
        args += [CONFIRM_REGION, confirm_region]  # bin/teardown.sh checks it against its region
    return runner.launch(
        ["bin/teardown.sh", *args],
        {},
        yes=yes,
        env=env,
        dry={},
        start_args=["--execute"],
    )


@command(group, kind=READ, name="network-context")
@click.option("--vpc-id", required=True, help="The existing VPC.")
@click.option("--subnets", required=True, metavar="S,S[,...]", help="Its private subnets, one per AZ, two AZs or more.")
def network_context_(env: Env, vpc_id: str, subnets: str) -> None:
    """Print the pai.toml lines that attach the stacks to an existing VPC.

    [network]: vpc_id and private_subnets in AZ order. Reads the subnets.

    Refuses a missing subnet, one that maps public IPs or assigns IPv6 addresses, two in one AZ and fewer than two
    AZs. The lines go into pai.toml, not -c; on a deployed stack set, only append subnets to the list."""
    ids = [s.strip() for s in subnets.split(",") if s.strip()]
    for line in network_context(aws.session(env), vpc_id, ids):
        click.echo(line)


@command(group, kind=READ, name="gpu-bucket-context")
def gpu_bucket_context_(env: Env) -> None:
    """Print the pai.toml lines that name the artifacts bucket and its KMS key to another region's stacks.

    For PhysicalAiAutoDataLake ([storage.replica]), PhysicalAiAutoLineage ([stages.lineage]) and
    PhysicalAiAutoSearchRuntime ([stages.search-runtime]) when the GPU stacks run in another region. Merge the
    sections that you use into pai.toml (git-ignored), never into the tracked cdk.json: the key ARN holds the account
    ID. A table that pai.toml already has gets the keys added to it (TOML allows each table once)."""
    try:
        sections = gpu_bucket_context(aws.session(env))
    except contract.ContractError as e:
        raise click.ClickException(f"{e}: {hints.cmd('infra deploy PhysicalAiAutoArtifacts')}") from None
    blocks = ["\n".join([f"# {stack}", *lines]) for stack, lines in sections.items()]
    click.echo("\n\n".join(blocks))
    click.echo(
        "note: merge the sections that you use into pai.toml; add the keys to a table that pai.toml already has "
        "(TOML allows each table once)",
        err=True,
    )


@command(group, kind=READ, name="cost-tags")
def cost_tags(env: Env) -> int:
    """Billing status of the cost-allocation tag keys (us-east-1).

    PhysicalAiAutoOps activates the tags with [ops] activate_cost_tags = true in pai.toml (docs/cost-model.md). Exit
    codes: 3 an API failure, 4 a key not active or not seen yet."""
    return runner.run(["bin/cost-tags.sh"], {}, env)


@command(group, kind=READ)
def dashboard(env: Env) -> None:
    """Print the URL of the PhysicalAiAutoOps CloudWatch dashboard."""
    try:
        click.echo(dashboard_url(aws.session(env)))
    except contract.ContractError as e:
        raise click.ClickException(f"{e}: {hints.cmd('infra deploy PhysicalAiAutoOps')}") from None


COMMANDS = (group,)
