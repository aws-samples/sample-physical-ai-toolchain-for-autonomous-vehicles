"""`pins`: find, check and compare the pinned versions of pins/ (docs/pinned-dependencies.md). The logic is in
lib/pins.py."""

import sys

import click

from pipeline_cli.core import aws, hints, mask
from pipeline_cli.core.env import Env
from pipeline_cli.core.kinds import OFFLINE, READ, command, json_option, print_json
from pipeline_cli.lib import pins as lib

group = click.Group(
    "pins",
    help="Find, check and compare the pinned versions (pins/); offline but outdated (the "
    "internet), deployed (S3) and status (both, with the recommended updates).",
)


@command(group, kind=OFFLINE, name="list")
@click.option("--kind", type=click.Choice(lib.KINDS), help="Only the pins of this kind.")
@json_option
def list_(kind: str | None, as_json: bool) -> None:
    """Every pin: name, kind, the Dependabot ecosystem that moves it (- a person does), source file:line, value."""
    rows = lib.rows(lib.loader(), kind)
    if as_json:
        print_json(rows)
        return
    width = max((len(r["name"]) for r in rows), default=0)
    for r in rows:
        click.echo(
            f"{r['name']:<{width}}  {r['kind']:<5}  {r['dependabot'] or '-':<6}  {r['source']}  "
            f"{lib.text_value(r['value'], 100)}"
        )


@command(group, kind=OFFLINE)
@click.argument("name")
@json_option
def show(name: str, as_json: bool) -> None:
    """One pin: its value and source line, its PIN_ name, the files that use it, what to deploy and refresh after a
    change, and the upgrade steps of its kind.

    NAME: a pin's name (PIN_ prefix or not), a pip set's directory (ingest-qc) or a stacks/pins.py constant."""
    mod = lib.loader()
    d = lib.show(mod, lib.find(mod, name))
    if as_json:
        print_json(d)
        return
    value = d["value"]
    shown = (
        [f"  {v}" for v in value]
        if isinstance(value, list)
        else [f"  {k}  {v}" for k, v in value.items()]
        if isinstance(value, dict)
        else [f"  {value}"]
    )
    ci = d["meta"].get("scope") == "ci"
    why = "a CI pin of pins/ci.toml" if ci else "a lock file" if d["kind"] == "lock" else "a file map"
    lines = [
        f"{d['name']}  ({d['kind']})",
        *shown,
        f"source:     {d['source']}" + (f"  (from {d['meta']['ref']})" if d["meta"].get("ref") else ""),
        f"pins.env:   {d['pin'] or f'- (not in pins.env: {why})'}",
        f"constants:  {', '.join(f'stacks/pins.py {c}' for c in d['constants']) or '-'}",
        f"upstream:   {d['upstream'] or '-'}",
        f"dependabot: {d['dependabot'] or 'no (' + hints.cmd('pins outdated') + ', and the steps below)'}",
    ]
    if d["same_value"]:
        lines.append(f"same value: {', '.join(d['same_value'])} (separate pins: change each on purpose)")
    lines.append("used by:" + ("" if d["used_by"] else "    nothing outside pins/ yet"))
    lines += [
        f"  {u['path']}:{','.join(map(str, u['lines'][:8]))}{' …' if len(u['lines']) > 8 else ''}" for u in d["used_by"]
    ]
    dep = d["deploy"]
    if ci:
        lines += ["after a change:", "  deploy:   none (only the workflows read it; pins.env does not change)"]
    else:
        copies = (
            f"the readers of the pins.env of {', '.join(dep['copies'])} use it"
            if dep["copies"]
            else "no reader of a deployed pins.env uses it"
        )
        lines += [
            "after a change:",
            f"  deploy:   {dep['command']}",
            f"            ({copies}: {dep['deployed']} names the copies that differ in pins their readers use)",
            f"  desktop:  {dep['desktop']}"
            + ("  (the desktop reads it)" if dep["desktop_reads"] else "  (a running desktop's /opt/pins.env)"),
        ]
    if dep["cache"]:
        lines.append(f"  cache:    {dep['cache']}  (the shared cache holds the old one)")
    lines.append(f"upgrade ({d['kind']}):")
    lines += [f"  {i}. {s}" for i, s in enumerate(d["steps"], 1)]
    click.echo("\n".join(lines))


@command(group, kind=OFFLINE)
def env() -> None:
    """The text of pins.env as the stacks upload it (PIN_<NAME>='<value>', PIN_SOURCE_SHA256, PIN__END=1)."""
    sys.stdout.write(lib.loader().env_file())


@command(group, kind=OFFLINE)
@json_option
def check(as_json: bool) -> int:
    """The one-source rules: pins/ loads; no value of pins/ is written in code outside it; every PIN_ name in
    scripts/, bin/ and containers/ is defined and a runner loads pins.env before it uses one; each pins/ directory
    Dependabot reads is in exactly one .github/dependabot.yml block, and the root files it reads are in a block of
    their ecosystem. Exit codes: 1 a finding."""
    found = lib.check()
    if as_json:
        print_json(found)
    else:
        for f in found:
            click.echo(f)
        click.echo(f"{len(found)} findings" if found else "ok: no findings", err=True)
    return 1 if found else 0


@command(group, kind=OFFLINE)
@click.option("--kind", type=click.Choice(lib.OUTDATED_KINDS), help="Only the pins of this kind.")
@json_option
def outdated(kind: str | None, as_json: bool) -> None:
    """The git, Hugging Face, tool and image pins against the upstream's newest (no AWS).

    git ls-remote (a git pin's release tags and HEAD, the release tags of a tool's GitHub repository), the Hugging
    Face API (main's commit) and each image registry's v2 API (the tag list and the digest that the pinned tag names
    now, with an anonymous pull token; nothing is pulled), each with a timeout. The state: release (a newer release
    than the pin's; for an image, a newer tag of the same shape, so 3.13-slim after 3.12-slim), head (the pin is at no
    release and the branch head moved; for an image, its tag names another digest now: a rebuild), current,
    not-checked (its upstream did not answer, sent no usable answer or wants a login: "not checked: <why>"), no-lookup
    (the vendor's page). Dependabot's pull requests move the public images, pip and npm pins. Nothing changes: an
    upgrade is `pins show NAME`'s steps. Exit codes: 1 no upstream answers."""
    try:
        rows = lib.outdated(lib.loader(), kind)
    except lib.Offline as e:
        raise click.ClickException(
            f"offline? {e}. pins outdated reads git ls-remote (github.com), huggingface.co and "
            "the image registries (no AWS)"
        ) from None
    if as_json:
        print_json(rows, masked=True)
        return
    width = max((len(r["name"]) for r in rows), default=0)
    for r in rows:
        click.echo(
            mask.one_line(
                f"{r['name']:<{width}}  {r['kind']:<5}  {r['state']:<11}  "
                f"{lib.text_value(r['pinned'], 42):<42}  {r['latest']}  {r['status']}",
                400,
            )
        )


@command(group, kind=READ)
@json_option
def deployed(env: Env, as_json: bool) -> int:
    """The deployed pins.env copies against the checkout's: PhysicalAiAutoBase's code/scripts/pins.env (--region; its
    readers: the launches and the desktop), PhysicalAiAutoIngest's and PhysicalAiAutoSearch's (--src-region). A copy
    differs in pins its readers use (deploy its stack; the launches refuse such a copy) or only in pins they do not use
    (no deploy is due; the launches print a note). Exit codes: 1 a copy differs in pins its readers use, or is
    missing."""
    rows = lib.deployed(aws.session(env), lib.loader())
    if as_json:
        print_json(rows, masked=True)
    else:
        click.echo("\n".join(_deployed_lines(rows)))
    return 1 if lib.stale_copies(rows) else 0


def _deployed_lines(rows: list[dict], indent: str = "") -> list[str]:
    out = []
    for r in rows:
        n = r["differs"]
        extra = (
            f" ({len(n)}: {', '.join(n[:6])}{' …' if len(n) > 6 else ''})"
            if n
            else " (no PIN_ value: other pins/ content)"
            if r["status"] == lib.USES
            else ""
        )
        if r["status"] == lib.USES and r.get("launches_stop") is False:
            extra += "; the launches do not stop"
        then = f", then {r['desktop']}" if r.get("desktop") else ""
        out.append(
            indent
            + mask.one_line(f"{r['stack']:<15} {r['region']:<14} {r['key']:<25} {r['status']}{extra}", 400)
            + (f"  → {r['deploy']}{then}" if r["deploy"] else "")
        )
    return out


def _upstream_line(r: dict, width: int) -> str:
    page = r["compare"] or r["url"]
    follows = f" (moves with {r['follows']})" if r.get("follows") else ""
    return mask.one_line(
        f"    {r['name']:<{width}}  {r['kind']:<4}  {lib.text_value(r['pinned'], 42):<42}  "
        f"{r['latest']}  {r['status']}{follows}" + (f"  {page}" if page else ""),
        500,
    )


def _gate_lines(g: dict | None, indent: str) -> list[str]:
    """A Spec component pin's gate: its plans when a run can override its pins, else the check after the deploy."""
    if g and g["overridable"]:
        return [
            f"{indent}gate first: the component {g['component']} of your Flywheel Spec (plans: the owner starts "
            "them, and approves before the deploy)",
            *(f"{indent}  {c}" for c in g["commands"]),
        ]
    if g:
        return [
            f"{indent}after the deploy: {g['commands'][0]} (the component {g['component']} of your Flywheel "
            "Spec; no run can override its pins)"
        ]
    return []


def _head_lines(r: dict, width: int) -> list[str]:
    """A moved head; a Spec component's pin also gets its gate and steps."""
    if not r.get("gate"):
        return [_upstream_line(r, width)]
    ahead = ["      a release exists: its compare page says whether it is ahead of the pin"] if r["release"] else []
    return [_upstream_line(r, width), *ahead, *_gate_lines(r["gate"], "      "), f"      steps:   {r['show']}"]


def _recommended_lines(r: dict) -> list[str]:
    out = [
        mask.one_line(f"  {r['name']} ({r['kind']}): {lib.text_value(r['pinned'], 42)} → {r['release']}"),
        *(
            mask.one_line(f"    {k:<9}{v}", 500)
            for k, v in (("release:", r["url"]), ("compare:", r["compare"]), ("licence:", r["licence"]))
            if v
        ),
        *(
            f"    with:    {w['name']}: move it too, to its value at {r['release']} ({w['source']} says what it is)"
            for w in r["with"]
        ),
        *_gate_lines(r["gate"], "    "),
    ]
    then = [c for c in (*(p["command"] for p in r["deploy"]), r["desktop"], r["cache"]) if c]
    out += [
        f"    then:    {', then '.join(then)}" if then else "    then:    no deploy (only the CI workflows read it)",
        f"    steps:   {r['show']}",
    ]
    return out


@command(group, kind=READ)
@click.option("--kind", type=click.Choice(lib.OUTDATED_KINDS), help="Only the upstream of the pins of this kind.")
@json_option
def status(env: Env, kind: str | None, as_json: bool) -> int:
    """What to update, in one read. Deployed: the deployed pins.env copies against the checkout's (pins deployed).
    Upstream: the git, Hugging Face, tool and image pins against the upstream's newest (pins outdated: newer releases,
    branch heads moved, with the gate of a pin of your Flywheel Spec, not checked, how many are current). Recommended: for each newer release, its release and
    compare pages, the licence record to read (THIRD_PARTY_LICENSES.md, a NOTICE file), "gate first" with the plans of
    a version canary when a component of your Flywheel Spec holds the pin, the deploy plan, and `pins show NAME` for
    the steps. Dependabot: the public image, pip and npm pins that its pull requests move, and its blocks. Security: the
    findings of the vulnerability scan accepted in .trivyignore.yaml, with their end and state, and how to run the
    scan. Nothing changes.
    Exit codes: 1 a copy differs in pins its readers use, is missing, or could not be read."""
    d = lib.status(aws.session(env), lib.loader(), kind)
    dep, up, db = d["deployed"], d["upstream"], d["dependabot"]
    code = 1 if dep["error"] or lib.stale_copies(dep["rows"]) else 0
    if as_json:
        print_json(d, masked=True)
        return code
    lines = [
        "Deployed",
        *(
            _deployed_lines(dep["rows"], "  ")
            if not dep["error"]
            else [f"  {dep['error']}: {hints.cmd('pins deployed')} says why"]
        ),
        "Upstream",
    ]
    if up["error"]:
        lines.append(mask.one_line(f"  {up['error']}. It reads git ls-remote (github.com) and huggingface.co", 500))
    width = max((len(r["name"]) for k in ("releases", "heads", "not_checked") for r in up[k]), default=0)
    for key, title in (("releases", "Newer releases"), ("heads", "Branch heads moved"), ("not_checked", "Not checked")):
        if up[key]:
            lines.append(f"  {title} ({len(up[key])})")
            for r in up[key]:
                lines += _head_lines(r, width) if key == "heads" else [_upstream_line(r, width)]
    if not up["error"]:
        lines.append(
            f"  {up['current']} current"
            + (f", {up['no_lookup']} with no lookup (the vendor's page)" if up["no_lookup"] else "")
        )
    lines.append("Recommended" + ("" if d["recommended"] else "  (no newer release)"))
    for r in d["recommended"]:
        lines += _recommended_lines(r)
    lines += [
        "Dependabot",
        f"  {db['note']}",
        "  pins: " + ", ".join(f"{e} {n}" for e, n in sorted(db["pins"].items())),
        *(
            f"  block {b['ecosystem']}: {', '.join(b['directories'][:4])}"
            + (f" … ({len(b['directories'])} directories)" if len(b["directories"]) > 4 else "")
            for b in db["blocks"]
        ),
        *([f"  {db['error']}"] if db["error"] else []),
    ]
    sec = d["security"]
    lines += [
        "Security  (the findings of the vulnerability scan accepted in .trivyignore.yaml, until their end)",
        *(
            f"  {f['id']:<16} {f['state']:<12} until {f['expired_at']}"
            + (f" ({f['days_left']} days)" if f["days_left"] is not None and f["days_left"] >= 0 else "")
            for f in sec["accepted"]
        ),
        *([f"  {sec['error']}"] if sec["error"] else []),
        "  read: " + ", ".join(sec["pages"]),
        "  scan (CI runs it on a pin change, on main and weekly; by hand on Linux x86_64): " + " && ".join(sec["scan"]),
    ]
    if d["spec_error"]:
        lines.append(
            mask.one_line(
                f"Flywheel Spec: it does not read ({d['spec_error']}), so no gate is shown: "
                f"{hints.cmd('flywheel registry check')} says why",
                500,
            )
        )
    click.echo("\n".join(lines))
    return code


COMMANDS = (group,)
