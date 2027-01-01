"""Command kinds (D3): read and secret add the AWS options, run adds them, --yes (a flag only: no envvar, no short or
no --no- form) and --json (one JSON object on stdout, every other line on stderr). An UPPER_CASE parameter is a
pass-through (R1)."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Iterator

import click
from botocore.exceptions import BotoCoreError, ClientError
from click.core import ParameterSource

from pipeline_cli.core import aws, mask
from pipeline_cli.core import env as env_mod
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound

READ, RUN, SECRET, OFFLINE = "read", "run", "secret", "offline"
KINDS = (READ, RUN, SECRET, OFFLINE)
AWS_KINDS = (READ, RUN, SECRET)
ARGS = "pipeline_cli.args"  # ctx.meta: the words after the program name, for the "start it:" line
REGIONS = "pipeline_cli.regions"  # ctx.meta: {flag: (as given, as resolved)}, for the same line
RESULT = "pipeline_cli.result"  # ctx.meta: the --json result, filled by core.runner
YES_HELP = "Start it. Without --yes the command prints its plan and the launcher's dry run, and starts nothing."
JSON_RESULT_HELP = (
    "Print one JSON object on stdout: the plan's result and its start command, or the start's run reference and the "
    "next command. The plan, the launcher's output and every other line go to stderr."
)
AWS_FAILURES = (BotoCoreError, ClientError, aws.ReadOnlyError, NotFound)
# One masked line and exit 1 (the libraries' Refused are BadKeys). Any other ValueError is a bug and keeps its trace.
REFUSALS = (*AWS_FAILURES, BadKey, Forbidden)


def _aws_options() -> list[click.Option]:
    return [
        click.Option(
            ["--region"],
            help="GPU region [default: REGION, AWS_REGION, AWS_DEFAULT_REGION, .env, the profile's region]",
        ),
        click.Option(["--src-region"], help="Data-lake region [default: SRC_REGION, .env, --region]"),
        click.Option(["--profile"], help="AWS profile [default: AWS_PROFILE, .env]"),
    ]


def _yes_option() -> click.Option:
    return click.Option(["--yes"], is_flag=True, default=False, allow_from_autoenv=False, help=YES_HELP)


def _json_option() -> click.Option:
    return click.Option(
        ["--json", "as_json"], is_flag=True, default=False, allow_from_autoenv=False, help=JSON_RESULT_HELP
    )


class Command(click.Command):
    """A leaf command with its kind. An int that the callback returns is the exit code.
    json_result=False: no --json (ui serves until Ctrl-C, so it has no start result)."""

    def __init__(self, *args, kind: str, json_result: bool = True, **kwargs):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
        super().__init__(*args, **kwargs)
        self.kind = kind
        if kind in AWS_KINDS:
            self.params += _aws_options()
        if kind == RUN:
            if json_result:
                self.params.append(_json_option())
            self.params.append(_yes_option())

    def invoke(self, ctx: click.Context):
        if not (self.kind == RUN and ctx.params.pop("as_json", False)):
            return self._invoke(ctx)
        got = ctx.meta[RESULT] = {}
        yes = bool(ctx.params.get("yes"))
        try:
            with contextlib.redirect_stdout(sys.stderr):  # stdout holds the one JSON object
                rv = self._invoke(ctx)
        except click.ClickException as e:
            print_json(start_result(yes, got, e.exit_code, mask.one_line(e.format_message())), masked=True)
            raise
        except click.exceptions.Exit as e:
            print_json(start_result(yes, got, e.exit_code), masked=True)
            raise
        except (KeyboardInterrupt, EOFError, click.exceptions.Abort):  # Click exits 1 on Ctrl-C
            print_json(start_result(yes, got, 1, "Aborted!"), masked=True)
            raise
        print_json(start_result(yes, got, 0), masked=True)
        return rv

    def _invoke(self, ctx: click.Context):
        if self.kind in AWS_KINDS:
            p = ctx.params
            region, src_region = p.pop("region"), p.pop("src_region")
            try:
                env = p["env"] = env_mod.resolve(region, src_region, p.pop("profile"))
            except env_mod.EnvError as e:
                raise click.ClickException(str(e)) from None
            ctx.meta[REGIONS] = {"--region": (region, env.region), "--src-region": (src_region, env.src_region)}
        try:
            rv = super().invoke(ctx)
        except REFUSALS as e:
            raise click.ClickException(mask.for_terminal(str(e))) from None
        if isinstance(rv, int) and not isinstance(rv, bool) and rv != 0:
            ctx.exit(rv)
        return rv


class Root(click.Group):
    """The root group. It keeps its words, so a plan can print the same command with --yes."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        ctx.meta[ARGS] = list(args)
        return super().parse_args(ctx, args)


def command(group: click.Group | None = None, *, kind: str, name: str | None = None, **attrs):
    """@command(group, kind=RUN): a leaf command of `group` (None: a top-level command that cli.py adds)."""
    if group is None:
        return click.command(name, cls=Command, kind=kind, **attrs)
    return group.command(name, cls=Command, kind=kind, **attrs)


def env_value(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (tuple, list)):
        return " ".join(str(v) for v in value)
    return str(value)


def given(ctx: click.Context | None = None) -> dict[str, str]:
    """The pass-through options (UPPER_CASE names) given on the command line, as the launcher's env (R1)."""
    ctx = ctx or click.get_current_context()
    out = {}
    for p in ctx.command.params:
        if not (p.name and p.name.isupper()) or ctx.params.get(p.name) is None:
            continue
        source = ctx.get_parameter_source(p.name)
        # From the env only through the option's own envvar (T7), never a Click auto-envvar
        if source is ParameterSource.COMMANDLINE or (source is ParameterSource.ENVIRONMENT and p.envvar):
            out[p.name] = env_value(ctx.params[p.name])
    return out


json_option = click.option("--json", "as_json", is_flag=True, help="Print JSON instead of text.")


def result() -> dict | None:
    """The --json result of the run command that runs, else None."""
    ctx = click.get_current_context(silent=True)
    return ctx.meta.get(RESULT) if ctx else None


def start_result(yes: bool, got: dict, code: int, error: str | None = None) -> dict:
    """The --json object of a run command, from what core.runner put into got.
    Keys are only added, never renamed (docs/design/pai-cli.md)."""
    error = (error or got.get("error")) if code else None
    if yes:
        found = {k: got.get(k) for k in ("ref", "run_id", "next")}
        return {"started": bool(got.get("started")), **found, "exit": code, "error": error}
    return {
        "plan": "failed" if code else "passed",
        "start": None if code else got.get("start"),
        "exit": code,
        "error": error,
    }


def print_json(data, *, masked: bool = False) -> None:
    """Print data as indented JSON. masked: the data came from S3, written by hosts that ran model code."""
    text = json.dumps(data, indent=2, default=str, ensure_ascii=not masked)
    click.echo(mask.for_terminal(text) if masked else text)


class AbsPath(click.Path):
    """A local path made absolute before the child runs in the repo root (R5).
    abspath, not realpath: the command refuses or checks a link, this never follows it."""

    def convert(self, value, param, ctx):
        return os.path.abspath(super().convert(value, param, ctx))


def walk(cmd: click.Command, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], click.Command]]:
    """Every command and group under cmd (itself first), with the words that reach it."""
    yield path, cmd
    if isinstance(cmd, click.Group):
        for name in sorted(cmd.commands):
            yield from walk(cmd.commands[name], (*path, name))


def describe(path: tuple[str, ...], cmd: click.Command) -> dict:
    """One row of `commands --json`."""
    params = []
    for p in cmd.params:
        if getattr(p, "hidden", False):
            continue
        if isinstance(p, click.Argument):
            params.append({"argument": p.human_readable_name, "nargs": p.nargs, "required": p.required})
            continue
        choices = list(p.type.choices) if isinstance(p.type, click.Choice) else None
        params.append(
            {
                "flags": [*p.opts, *p.secondary_opts],
                "env": p.name if p.name.isupper() else None,
                "flag": p.is_flag,
                "multiple": p.multiple,
                "choices": choices,
                "help": p.help or "",
            }
        )
    return {
        "path": " ".join(path),
        "kind": getattr(cmd, "kind", None),
        "help": cmd.get_short_help_str(120),
        "options": params,
    }
