"""`agent`: the profile of the agent guard's auto mode and its audit log. Writes take --yes and are the operator's:
the guard denies --yes to agents in every mode (docs/design/agent-autonomy.md D12)."""

from __future__ import annotations

import json

import click

from pipeline_cli.core import hints, mask, runner
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.core.kinds import OFFLINE, command, json_option, print_json
from pipeline_cli.lib import agent_profile as lib

group = click.Group("agent", help="The profile of the agent guard's auto mode and its audit log (no AWS).")

YES = click.option(
    "--yes",
    is_flag=True,
    default=False,
    allow_from_autoenv=False,
    help="Write the profile. Without --yes the command prints its plan and writes nothing.",
)
DEFAULTS = {"max_job_hours": 0, "otherwise": "deny"}  # the guard's value for a key that the profile leaves out


def _current() -> tuple[str, dict | None]:
    path = lib.paths()["profile"]
    try:
        return path, lib.read_raw(path)
    except BadKey as e:
        raise click.ClickException(str(e)) from None


def _change(fn, *args) -> dict:
    try:
        return fn(*args)
    except (BadKey, NotFound) as e:
        raise click.ClickException(str(e)) from None


def _plan_or_write(path: str, old: dict | None, new: dict, yes: bool) -> None:
    before = {e["command"]: e for e in (old or lib.EMPTY)["allow"]}
    after = {e["command"]: e for e in new["allow"]}
    lines = [
        f"plan: write {path} (mode 0600; the guard reads it at each call of an agent started with PAI_AGENT_GUARD=auto)"
    ]
    lines += [f"  add {c}: {json.dumps(after[c], sort_keys=True)}" for c in sorted(set(after) - set(before))]
    lines += [
        f"  change {c}: {json.dumps(after[c], sort_keys=True)}"
        for c in sorted(set(after) & set(before))
        if after[c] != before[c]
    ]
    lines += [f"  remove {c}" for c in sorted(set(before) - set(after))]
    for key, default in DEFAULTS.items():
        was, now = (old or lib.EMPTY).get(key, default), new.get(key, default)
        if was != now:
            lines.append(f"  {key}: {was} -> {now}")
    if stuck := lib.blocked(new):
        lines.append(
            f"  note: max_job_hours is {new['max_job_hours']}, so auto can never start {', '.join(stuck)} "
            f"(job_hours above it): {hints.cmd('agent set --max-job-hours H')}"
        )
    if not yes:
        click.echo("\n".join(lines))
        if again := runner.again():
            click.echo(f"start it: {again}", err=True)
        return
    try:
        written = lib.write(path, new)
    except (OSError, BadKey) as e:
        raise click.ClickException(str(e)) from None
    # The whole profile, so that a change the operator did not ask for shows
    click.echo(f"wrote {path}; the guard reads:\n{json.dumps(written, indent=2, sort_keys=True)}")


@command(group, kind=OFFLINE)
@json_option
def profile(as_json: bool) -> None:
    """The profile of the auto mode: its path, whether the guard accepts it (and why not), its commands and limits,
    and the starts and job-hours that each recent session used. Reads no AWS and writes nothing."""
    s = lib.status()
    if as_json:
        print_json(s)
        return
    click.echo(f"profile: {s['profile']} ({'valid' if s['valid'] else 'not used: ' + s['error']})")
    data = s["profile_data"]
    if data:
        click.echo(f"  max_job_hours per session: {data['max_job_hours']}; otherwise: {data.get('otherwise', 'deny')}")
        for e in data["allow"]:
            click.echo(
                f"  {e['command']}: regions {', '.join(e['regions'])}; max_starts {e['max_starts']}; "
                f"job_hours {e['job_hours']}"
            )
        if not data["allow"]:
            click.echo("  no command is listed: auto allows nothing")
    click.echo(f"budget: {s['state']} ({len(s['sessions'])} session(s))")
    for sid, usage in sorted(s["sessions"].items(), key=lambda kv: str(kv[1].get("updated")))[-5:]:
        click.echo(
            f"  {sid}: starts {usage.get('starts')}, job_hours {usage.get('job_hours')}, updated {usage.get('updated')}"
        )
    click.echo(f"audit log: {s['audit']}")


@command(group, kind=OFFLINE)
@click.argument("words", nargs=-1, required=True)
@click.option(
    "--region",
    "regions",
    multiple=True,
    required=True,
    metavar="R",
    help="A region that the command may name in --region or --src-region (repeatable).",
)
@click.option("--max-starts", type=click.IntRange(min=1), required=True, help="Starts of this command per session.")
@click.option(
    "--job-hours",
    type=click.FloatRange(min=0),
    required=True,
    help="The job-hours that one start counts against max_job_hours.",
)
@YES
def allow(words: tuple[str, ...], regions: tuple[str, ...], max_starts: int, job_hours: float, yes: bool) -> None:
    """Add a run command to the auto mode's profile, or change its entry (the plan without --yes).

    WORDS: the command path, for example `launch transfer`. The guard's own check refuses a command in or under the
    human gates, secrets, ui, infra teardown, data erase or desktop stop|terminate. In auto mode the agent may then
    start that command alone on its line, with --region and --src-region as its first options and in this list,
    within the budgets. A start whose --types names a type that is not a tested type of its stage
    (stacks/sfn_runner/stages.py) asks you first: --job-hours is the charge for a start on the tested types."""
    path, old = _current()
    _plan_or_write(path, old, _change(lib.allow, old, " ".join(words), list(regions), max_starts, job_hours), yes)


@command(group, kind=OFFLINE)
@click.argument("words", nargs=-1, required=True)
@YES
def remove(words: tuple[str, ...], yes: bool) -> None:
    """Remove a command from the auto mode's profile (the plan without --yes)."""
    path, old = _current()
    _plan_or_write(path, old, _change(lib.remove, old, " ".join(words)), yes)


@command(group, name="set", kind=OFFLINE)
@click.option("--max-job-hours", type=click.FloatRange(min=0), help="The job-hours of all starts of one session.")
@click.option(
    "--otherwise",
    type=click.Choice(("deny", "ask")),
    help="The answer for a run command that the profile does not allow: deny, or ask the operator.",
)
@YES
def set_(max_job_hours: float | None, otherwise: str | None, yes: bool) -> None:
    """Set the session budget and the answer for unlisted run commands (the plan without --yes)."""
    if max_job_hours is None and otherwise is None:
        raise click.UsageError("give --max-job-hours or --otherwise")
    path, old = _current()
    _plan_or_write(path, old, _change(lib.set_limits, old, max_job_hours, otherwise), yes)


@command(group, kind=OFFLINE)
@click.option("--last", type=click.IntRange(min=0), default=20, show_default=True, help="Lines to show (0: all).")
@click.option("--session", help="Only this session ID.")
@json_option
def audit(last: int, session: str | None, as_json: bool) -> None:
    """The decisions of the guard's ask and auto modes, newest last: time, mode, decision, command and why. Reads no
    AWS and writes nothing."""
    rows = lib.audit(lib.paths()["audit"], last, session)
    if as_json:
        print_json(rows)
        return
    if not rows:
        click.echo("no decision of a guard mode is recorded")
    for r in rows:  # command and why hold an agent's words: no control character passes
        line = f"{r.get('time')}  {r.get('mode')}  {str(r.get('decision')):<5}  {r.get('command')}  ({r.get('why')})"
        click.echo(mask.for_terminal(line))


COMMANDS = (group,)
