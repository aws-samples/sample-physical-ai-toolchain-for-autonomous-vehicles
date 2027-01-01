"""`track`: experiment tracking in the MLflow App (docs/deploy-and-run.md).

TRACKING_URI and RESULTS come from the flags only, so a value left in the shell never sends results.
"""

import click

from pipeline_cli.core import kinds, runner
from pipeline_cli.core.kinds import RUN, SECRET, command

group = click.Group("track", help="Log runs to the MLflow App and open its UI.")
tracking_region = click.option(
    "--tracking-region", "TRACKING_REGION", metavar="REGION", help="The MLflow App's region [default: --region]."
)


@command(group, kind=RUN)
@click.option(
    "--run",
    "RUN",
    metavar="STAGE/RUN_ID",
    help="Only this run [default: every alpagym, alpasim and alpamayo2edge run].",
)
@tracking_region
@click.option(
    "--tracking-uri",
    "TRACKING_URI",
    metavar="URI",
    help="A self-hosted MLflow server, http(s)://127.0.0.1:<port>, instead of the App.",
)
@click.option(
    "--results",
    "RESULTS",
    flag_value="true",
    help="Log results (metrics) to the self-hosted server (sends RESULTS=true). The App "
    "takes results only when deployed with [tools.tracking] results = true in pai.toml.",
)
def log(env, yes, **_):
    """Index the artifacts bucket's run records in MLflow.

    bin/track.sh log. A self-hosted server's login comes from MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD
    in the environment."""
    return runner.launch(["bin/track.sh", "log"], kinds.given(), yes=yes, env=env)


@command(group, kind=SECRET)
@tracking_region
def ui(env, **_):
    """Print a single-use MLflow UI login URL.

    bin/track.sh ui, to this terminal only: the URL logs in whoever opens it."""
    runner.exec_(["bin/track.sh", "ui"], kinds.given(), env)


COMMANDS = (group,)
