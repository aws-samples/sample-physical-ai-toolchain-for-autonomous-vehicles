"""The root group and the `commands` listing. Each module in commands/ adds its COMMANDS: a new group needs no edit
here."""

import importlib
import pkgutil

import click

from pipeline_cli import commands as _package
from pipeline_cli.core import kinds, repo
from pipeline_cli.core.kinds import OFFLINE, command, describe, json_option, print_json, walk

MODULES = [importlib.import_module(f"{_package.__name__}.{m.name}") for m in pkgutil.iter_modules(_package.__path__)]

HELP = """Operator CLI of the Physical AI Toolchain for Autonomous Vehicles on AWS.

A command that bills, deploys, destroys, uploads or writes prints its plan (the launcher's own dry run) and starts
nothing without --yes. `commands` lists every command with its kind.

Exit codes: the launcher's own code; 1 refused by the CLI; 2 usage error (the scripts' precondition code too); 130
interrupted. A plan that passes exits 0."""


@command(kind=OFFLINE, name="commands")
@json_option
def commands_(as_json: bool) -> None:
    """List every command with its kind: read, run (plans without --yes), secret or offline."""
    rows = [describe(path, c) for path, c in walk(root) if not isinstance(c, click.Group)]
    if as_json:
        print_json(rows)
        return
    width = max(len(r["path"]) for r in rows)
    for r in rows:
        click.echo(f"{r['path']:<{width}}  {r['kind']:<7}  {r['help']}")


root = kinds.Root(
    name="pipeline_cli",
    help=HELP,
    commands=[commands_, *(c for m in MODULES for c in m.COMMANDS)],
    context_settings={"max_content_width": 120},
)


def main() -> None:
    root.main(prog_name=repo.cli_name())
