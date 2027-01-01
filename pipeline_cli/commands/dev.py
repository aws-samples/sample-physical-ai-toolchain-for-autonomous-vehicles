"""`dev`: the offline checks, the same pytest commands as `make test` and `make nag` (R17)."""

import os
import sys
from pathlib import Path

import click

from pipeline_cli.core import repo, runner
from pipeline_cli.core.kinds import OFFLINE, command
from pipeline_cli.lib import changed_tests

# Set only by the command that means them, never inherited from the shell.
SWITCHES = ("UPDATE_SNAPSHOTS", "PAI_REQUIRE_NAG")
PASS_ARGS = {"ignore_unknown_options": True}
# Each test file runs on one xdist worker, so its tests keep their order. make test passes the same options
# (tests/test_cli_dev.py).
PARALLEL = changed_tests.parallel(changed_tests.WORKERS)

group = click.Group("dev", help="Offline checks of the checkout: the tests, cdk-nag and the template snapshots.")


def checkout() -> Path:
    """The checkout to test: the current directory's work tree if it is this repository, else repo.ROOT."""
    r = runner.capture(["git", "-C", os.getcwd(), "rev-parse", "--show-toplevel"], timeout=30)
    top = Path(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None
    return top if top and (top / "pipeline_cli" / "commands" / "dev.py").is_file() else repo.ROOT


def _pytest(args: tuple[str, ...], *, switch: str | None = None) -> int:
    root = checkout()
    if root != repo.ROOT:
        click.echo(f"checkout: {root}")
    return runner.run([sys.executable, "-m", "pytest", *args], {switch: "1"} if switch else {}, drop=SWITCHES, cwd=root)


def _reasons(test: str, rules: dict[str, list[str]]) -> str:
    """`rule path, path and N more; rule …` (a changed test file: `changed`)."""
    out = []
    for rule, paths in rules.items():
        paths = [p for p in paths if p != test]
        shown = ", ".join(paths[:2]) + (f" and {len(paths) - 2} more" if len(paths) > 2 else "")
        out.append(f"{rule} {shown}" if shown else rule)
    return "; ".join(out)


@command(
    group,
    kind=OFFLINE,
    context_settings=PASS_ARGS,
    # From PARALLEL, so the help shows the command that runs.
    help=f"The offline test suite (make test), in parallel: python -m pytest {' '.join(PARALLEL)} [PYTEST_ARGS]... "
    "(-n 2: fewer workers, -n 0: one process). With --changed, only the test files for the changed paths.",
)
@click.option(
    "--changed",
    is_flag=True,
    help="Only the test files for the uncommitted and untracked files, each printed with its reason, and a "
    "small safety set (pipeline_cli/lib/changed_tests.py has the rules).",
)
@click.option(
    "--base", metavar="REF", help="With --changed: also the files of git diff REF...HEAD (a branch's commits)."
)
@click.argument("pytest_args", nargs=-1, type=click.UNPROCESSED)
def test(changed: bool, base: str | None, pytest_args: tuple[str, ...]) -> int:
    if not changed:
        if base is not None:
            raise click.UsageError("--base needs --changed")
        return _pytest((*PARALLEL, *pytest_args))
    root = checkout()
    sel = changed_tests.select(root, changed_tests.changed_paths(root, base))
    if not sel.tests:
        click.echo(
            "Nothing changed (uncommitted, untracked" + (f", {base}...HEAD" if base else "") + "): no tests to run."
        )
        return 0
    width = max(map(len, sel.tests))
    for t, rules in sel.tests.items():
        click.echo(f"{t:<{width}}  {_reasons(t, rules)}")
    if sel.uncovered:
        click.echo("Only the safety set covers: " + ", ".join(sel.uncovered))
    files, paths = len(sel.tests), len(sel.changed)
    most = changed_tests.workers(files)
    click.echo(
        f"{files} test file{'s' * (files != 1)} for {paths} changed path{'s' * (paths != 1)}, "
        + (f"at most {most} workers" if most else "one process")
    )
    return _pytest((*changed_tests.parallel(files), *sel.tests, *pytest_args))


@command(group, kind=OFFLINE, context_settings=PASS_ARGS)
@click.argument("pytest_args", nargs=-1, type=click.UNPROCESSED)
def nag(pytest_args: tuple[str, ...]) -> int:
    """cdk-nag AwsSolutions on every stack (make nag)."""
    return _pytest(("tests/test_synth.py", "-k", "cdk_nag", "-v", *pytest_args), switch="PAI_REQUIRE_NAG")


@command(group, kind=OFFLINE, context_settings=PASS_ARGS)
@click.argument("pytest_args", nargs=-1, type=click.UNPROCESSED)
def snapshots(pytest_args: tuple[str, ...]) -> int:
    """The test suite with UPDATE_SNAPSHOTS=1: rewrites tests/snapshots/ (review git diff tests/snapshots)."""
    return _pytest((*PARALLEL, *pytest_args), switch="UPDATE_SNAPSHOTS")


COMMANDS = (group,)
