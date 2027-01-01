"""`secrets`: the HF and NGC secrets in Secrets Manager; values only from the hidden prompt or stdin."""

import click

from pipeline_cli.core import kinds, runner
from pipeline_cli.core.env import Env
from pipeline_cli.core.kinds import RUN, command
from pipeline_cli.lib.infra import region_words

group = click.Group("secrets", help="Store the HF and NGC secrets (values from the hidden prompt or stdin only).")

WHAT = ("all", "hf", "ngc")


@command(group, kind=RUN, name="set")
@click.argument("what", type=click.Choice(WHAT), default="all")
@click.option(
    "--regions",
    "REGIONS",
    type=region_words,
    metavar="R,R",
    help="Write the same values to these regions [default: --region]; LakeHfToken goes to --src-region.",
)
@click.option(
    "--overwrite",
    "OVERWRITE",
    is_flag=True,
    default=None,
    help="Replace a value that is already set (sends OVERWRITE=1; without it such a value exits 3).",
)
@click.option(
    "--skip-hf-check",
    "SKIP_HF_CHECK",
    is_flag=True,
    default=None,
    help="Skip the Hugging Face token and licence check (sends SKIP_HF_CHECK=1).",
)
def set_(env: Env, yes: bool, what: str, **_) -> int:
    """Store the HF token or the NGC key (the plan without --yes).

    In each region, through bin/bootstrap-secrets.sh. The HF token goes to HfToken in each region of --regions and to
    LakeHfToken of PhysicalAiAutoLakeCacheFill in the data-lake region (--src-region); in a one-region layout, that
    region holds both. A data-lake region without that stack is skipped with one line, and HfToken is still written.

    WHAT: all (the HF token, then the NGC key), hf or ngc.

    Without --yes: each target with its region and whether it already has a value; no prompt, no stdin, no value read.
    With --yes: the values from the hidden prompt, or from stdin one per line (an empty line skips that value); never
    an option, the environment or a file name. Every target is checked before the first write. Exit codes: 2 the HF
    token is refused, 3 a value is already set (--overwrite), 4 an AWS error."""
    return runner.launch(["bin/bootstrap-secrets.sh", what], kinds.given(), yes=yes, env=env)


COMMANDS = (group,)
