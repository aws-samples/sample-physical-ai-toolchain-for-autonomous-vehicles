"""`config`: show the settings of pai.toml and write it once from pai.example.toml. The schema is stacks/config.py
(ADR-009)."""

import click

from pipeline_cli.core import hints, repo, runner
from pipeline_cli.core.kinds import OFFLINE, command, json_option, print_json

group = click.Group("config", help="The deployment settings in pai.toml: show them, write the file (no AWS).")


def _given(context: tuple[str, ...]) -> dict[str, str]:
    out = {}
    for kv in context:
        key, sep, value = kv.partition("=")
        if not sep or not key:
            raise click.UsageError(f"-c {kv}: expected KEY=VALUE")
        out[key] = value
    return out


def _cfg():
    return repo.config()


@command(group, kind=OFFLINE)
@click.option(
    "-c",
    "--context",
    "context",
    multiple=True,
    metavar="KEY=VALUE",
    help="A -c key as a run would pass it (repeatable): show what it changes.",
)
@json_option
def show(context: tuple[str, ...], as_json: bool) -> None:
    """Each setting: its value and where it comes from (default, pai.toml, cdk.json, -c).

    pai.toml is this deployment's file (PAI_CONFIG names another one). The context of cdk.json and a -c on the command
    line win over it. --json adds the full description of each setting (pai.example.toml has a one-line note). Reads no
    AWS."""
    cfg = _cfg()
    try:
        rows = cfg.rows(given=_given(context))
    except cfg.ConfigError as e:
        raise click.ClickException(str(e)) from None
    path, cdk = cfg.config_path(), cfg.deployment_keys(cfg.cdk_json_context())
    left = sorted(k for k in cdk if k not in cfg.BY_CTX)
    if as_json:
        print_json(
            {
                "pai_toml": str(path),
                "exists": path.exists(),
                "settings": rows,
                "cdk_json_keys": sorted(cdk),
                "cdk_json_unknown": left,
            }
        )
        return
    click.echo(
        f"pai.toml: {path}"
        if path.exists()
        else f"pai.toml: none ({path}); every setting has its default: {hints.cmd('config init')} writes it"
    )
    width = min(48, max(len(f"{r['key']} = {_value(cfg, r)}") for r in rows))
    section = None
    for r in rows:
        if r["section"] != section:
            section = r["section"]
            click.echo(f"\n[{section}]")
        shown = f"{r['key']} = {_value(cfg, r)}"
        ctx = f"  -c {r['context']}" if r["context"] else ""
        click.echo(f"  {shown:<{width}}  {r['source']:<8}{ctx}")
    if cdk:
        click.echo(
            f"\ncdk.json holds deployment keys ({', '.join(sorted(cdk))}): they win over pai.toml; "
            "move them into pai.toml, then delete them from cdk.json"
        )
    if left:
        click.echo(f"cdk.json keys that no setting has: {', '.join(left)}")


def _value(cfg, row: dict) -> str:
    if row["value"] is None:
        return f"(none: {row['where']})" if row["where"] else "(none)"
    return cfg.toml_value(row["value"])


@command(group, kind=OFFLINE)
@click.option(
    "--yes",
    is_flag=True,
    default=False,
    allow_from_autoenv=False,
    help="Write the file. Without --yes the command prints its plan and writes nothing.",
)
def init(yes: bool) -> None:
    """Write pai.toml from pai.example.toml (the plan without --yes).

    The file sets the reference setup of pai.example.toml; every other setting stays commented out. The plan names
    each setting that the file sets. Comment out what you do not want before a deploy. It never writes over a
    pai.toml."""
    cfg = _cfg()
    path = cfg.config_path()
    if path.exists():
        raise click.ClickException(
            f"{path} exists: edit it ({hints.cmd('config show')} shows each value); init writes a new file only"
        )
    lines = [f"plan: write {path} from {cfg.EXAMPLE} (the reference setup set, every other setting commented out)"]
    lines += [f"  reference setup: {cfg.line(cfg.BY_KEY[sk].ctx, v)}" for sk, v in cfg.REFERENCE.items()]
    if not yes:
        click.echo("\n".join(lines))
        click.echo("after it: comment out in pai.toml the settings that you do not want, before a deploy")
        if again := runner.again():
            click.echo(f"start it: {again}", err=True)
        return
    text = cfg.render(cfg.REFERENCE)
    cfg.check(cfg.parse_toml(text, path.name), path.name)  # what it writes reads back
    path.write_text(text)
    click.echo(f"wrote {path} (the reference setup of {cfg.EXAMPLE})")
    click.echo(f"next: {hints.cmd('config show')}")


COMMANDS = (group,)
