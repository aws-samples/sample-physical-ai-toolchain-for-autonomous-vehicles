"""`lineage`: the data lineage graph (PhysicalAiAutoLineage, -c lineage=true)."""

import click

from pipeline_cli.core import runner
from pipeline_cli.core.kinds import RUN, command

group = click.Group("lineage", help="Build the data lineage graph.")


@command(group, kind=RUN)
def build(env, yes):
    """Rebuild the lineage graph (one billed instance).

    bin/lineage.sh in the data-lake region: the runner rebuilds the graph, writes lineage/brief/ and terminates
    itself. The plan checks the stack, that no runner is running, and the permissions (run-instances --dry-run)."""
    return runner.launch(["bin/lineage.sh"], {}, yes=yes, env=env.lake())


COMMANDS = (group,)
