"""`ui`: the local pipeline UI, served in this process on 127.0.0.1 only (no address option).

Read-only unless --operate, whose buttons start billed work, so it serves only with --yes (R10). Exported OPERATE,
PORT or TRACKER_URL are never read. --help never loads pipeline_cli.ui, so the --theme and --mode choices are copies
(tests/test_pipeline_ui.py).
"""

import click

from pipeline_cli.core import runner
from pipeline_cli.core.kinds import RUN, command


# json_result=False: it serves in the foreground until Ctrl-C, so it has no start result.
@command(kind=RUN, name="ui", json_result=False)
@click.option("--port", type=click.IntRange(1024, 65535), metavar="N", help="Port on 127.0.0.1 [default: 8765].")
@click.option(
    "--operate",
    is_flag=True,
    help="Also serve the buttons that start runs, uploads, searches, cache fills and the desktop, and the "
    "Flywheel's Approve, Reject and Save review (registry and review writes with your credentials), each "
    "after its dry run. Serves only with --yes.",
)
@click.option(
    "--tracker-url",
    metavar="URL",
    help="Adds Open in tracker to each run page: https://…{run_id}…, or http://127.0.0.1:<port>/…{run_id}….",
)
@click.option(
    "--theme",
    type=click.Choice(["cloudscape", "instrument"]),
    help="The look: cloudscape, the AWS design system [default], or instrument, the dark instrument panel.",
)
@click.option(
    "--mode",
    type=click.Choice(["auto", "light", "dark"]),
    help="Light or dark: auto follows the system setting [default: auto]. The instrument theme is always dark.",
)
def ui(
    env, yes: bool, port: int | None, operate: bool, tracker_url: str | None, theme: str | None, mode: str | None
) -> int:
    """The local web UI: every step's runs, logs and outputs, read with your AWS credentials. Ctrl-C stops it."""
    from pipeline_cli.ui import server  # here, not at the top: importing the UI loads the repo's scripts

    try:  # before the plan, so a plan that passes also serves with --yes
        if tracker_url:
            server.tracker_template(tracker_url)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--tracker-url") from None
    if operate and not yes:
        click.echo(
            f"plan: serve the UI on http://{server.HOST}:{port or server.DEFAULT_PORT}/ with the buttons that "
            "start runs, uploads, searches, cache fills and the desktop, and the Flywheel's Approve, Reject and "
            "Save review (registry and review writes with your credentials), each after its own dry run",
            err=True,
        )
        if line := runner.again():
            click.echo(f"start it: {line}", err=True)
        return 0
    return server.serve(env, port=port, operate=operate, tracker=tracker_url, theme=theme, mode=mode)


COMMANDS = (ui,)
