"""`scenario`: compile a spec and preview it in esmini on AWS Batch (docs/scenario-builder.md).

A scene derived from PhysicalAI-AV is confidential: bind it on the desktop from /mnt/runs, not a copy. show prints
no measured value of its preview.
"""

import click

from pipeline_cli.core import aws, hints, kinds, mask, runner
from pipeline_cli.core.kinds import OFFLINE, READ, RUN, AbsPath, command, json_option, print_json
from pipeline_cli.lib import launch as lib_launch
from pipeline_cli.lib import scenario as lib
from pipeline_cli.lib.reader import Reader

group = click.Group(
    "scenario", help="Write, compile and check scenarios (offline), preview them on AWS Batch and read the previews."
)
SPEC = click.argument("spec", metavar="SPEC|DIR", type=AbsPath(exists=True))


def _lines(tag: str, items) -> None:
    for where, text in items:
        click.echo(mask.for_terminal(f"{tag} {where}: {text}"), err=True)


def _refused(fn, *args):
    """fn(*args), or None after its FAIL lines (the caller exits 2, nothing is written)."""
    try:
        return fn(*args)
    except lib.refusals() as e:
        _lines("FAIL", getattr(e, "fails", None) or [("input", str(e))])
        return None


def _summary(doc: dict, verb: str) -> None:
    _lines("WARN", doc["warnings"])
    click.echo(
        f"PASS {verb} {doc['name']}: route {doc['route']}, {doc['length_s']:g} s, map {doc['map']}, "
        f"actors {', '.join(doc['actors'])}, events {', '.join(doc['events'])}"
    )
    click.echo(f"  scenario.xosc sha256 {doc['sha256']['scenario.xosc']}")


@command(group, kind=OFFLINE)
@json_option
def templates(as_json):
    """The map templates, the example specs and the spec's fields.

    --json adds each field's type, unit, range, tested range, routes and effect: the table a spec is written from."""
    doc = lib.templates()
    if as_json:
        return print_json(doc)
    click.echo("Templates (map: {template: <name>}):")
    for name, t in doc["templates"].items():
        click.echo(f"  {name:<16} {t['description']}")
    click.echo("Examples (scripts/scenario/examples/):")
    for name, e in doc["examples"].items():
        click.echo(f"  {name:<16} {e['description']}")
    click.echo("Effects:")
    for name, text in doc["effects"].items():
        click.echo(f"  {name:<16} {text}")
    click.echo(f"Fields: {len(doc['fields'])} rows; " + hints.cmd("scenario templates", json=True))


@command(group, name="compile", kind=OFFLINE)
@click.argument("spec", type=AbsPath(exists=True, dir_okay=False))
@click.option(
    "--out",
    type=AbsPath(file_okay=False),
    help="The folder to write (default: build/scenarios/<name>/ of the checkout).",
)
@json_option
def compile_(spec, out, as_json):
    """Compile a spec to scenario.xosc, map.xodr and scenario.json.

    Writes nothing when a field fails (FAIL lines with its path, exit 2). The same spec gives the same bytes."""
    doc = _refused(lib.compile_to, spec, out)
    if doc is None:
        return 2
    if as_json:
        return print_json(doc)
    _summary(doc, "compiled")
    click.echo(f"  wrote {doc['out']}")
    click.echo("next: " + hints.cmd("scenario check", doc["out"]))
    if doc["route"] == "a":
        click.echo("then: " + hints.cmd("scenario bind", doc["out"], tracks="<scene.usdz>"))


@command(group, kind=OFFLINE)
@SPEC
@json_option
def check(spec, as_json):
    """Check a spec, or a compiled folder against its scenario.yaml.

    A folder passes only when each file equals the compile of its scenario.yaml: edit the spec, never the XML.
    Exits 0 on PASS, 2 on FAIL."""
    doc = _refused(lib.check, spec)
    if doc is None:
        return 2
    if as_json:
        return print_json(doc)
    _summary(doc, "checked")
    if doc["route"] == "a":
        click.echo("then: " + hints.cmd("scenario bind", spec, tracks="<scene.usdz>"))


@command(group, kind=OFFLINE)
@SPEC
@click.option(
    "--tracks",
    type=AbsPath(exists=True, dir_okay=False),
    required=True,
    help="The scene: a NuRec .usdz or its sequence_tracks.json.",
)
@click.option(
    "--nurec-run",
    help="The NuRec run of the scene, for the launch hint (default: the spec's map.scene; another run fails).",
)
@click.option("--bucket", help="The artifacts bucket, for the launch hint (default: a placeholder).")
@json_option
def bind(spec, tracks, nurec_run, bucket, as_json):
    """Propose a track of the scene for each actor (route a).

    A track passes the launch's rules: in sequence_tracks.json, CONTROLLABLE, a vehicle that moves at least 1 m.
    A bind: entry of the spec is kept when it passes. Prints the --openscenario-tracks value and the launch plan.
    Exits 0 when every actor has a track, 1 when one has none, 2 on FAIL."""
    doc = _refused(lib.bind, spec, tracks, nurec_run, bucket)
    if doc is None:
        return 2
    if as_json:
        print_json(doc)
        return 1 if doc["unbound"] else 0
    _lines("WARN", doc["warnings"])
    for a in doc["actors"]:
        for note in a["notes"]:
            click.echo(mask.for_terminal(f"NOTE {a['entity']}: {note}"), err=True)
        if a["track"] is None:
            click.echo(f"  {a['entity']:<16} no passing track")
            continue
        alt = f", also {', '.join(a['alternatives'])}" if a["alternatives"] else ""
        click.echo(
            mask.for_terminal(
                f"  {a['entity']:<16} track {a['track']} ({a['label']}, moves {a['displacement_m'] or 0.0:.1f} m, "
                f"{a['from']}{alt})"
            )
        )
    refused = ", ".join(f"{n} {reason}" for reason, n in sorted(doc["refused"].items()))
    click.echo(f"tracks: {doc['passing']} pass" + (f"; refused: {refused}" if refused else ""))
    if doc["unbound"]:
        click.echo(f"FAIL no passing track for {', '.join(doc['unbound'])}: pick another scene", err=True)
        return 1
    click.echo(f"--openscenario-tracks {doc['binding']}")
    if doc["has_map"] is False:
        click.echo(
            "NOTE the scene has no map.xodr: the AlpaSim launch needs --scene-map (docs/openscenario.md)", err=True
        )
    if doc["hint"]:
        click.echo("the compiled folder goes to S3 with the preview; then: " + doc["hint"])
    else:  # scenario.json holds bind:, so the folder of the launch is the compile after the edit
        click.echo(
            "next: put this binding into bind: of the spec, compile and preview it; then "
            f"{hints.cmd('scenario show', '<preview-run>')} prints the AlpaSim line of that folder"
        )


@command(group, kind=RUN)
@SPEC
@click.option(
    "--nurec-run",
    "NUREC_RUN",
    help="The NuRec run of the scene (sends NUREC_RUN) [default: the spec's map.scene; another run fails].",
)
def preview(spec, env, yes: bool, **_options) -> int:
    """Run a scenario in esmini on AWS Batch and render its preview (a billed Fargate job; prints RUN_ID).

    SPEC compiles first (to build/scenarios/<name>/); a DIR must equal the compile of its scenario.yaml. The start
    uploads the folder to datasets/scenarios/<name>/<sha12>/ of the artifacts bucket (unless the same files are there),
    allocates the run and submits the job, which checks the folder again, runs esmini without privileges, measures the
    verdict and writes runs/stage=scenario/…/ (videos, tracks.json, verdict.json). The verdict measures an Ego that
    keeps its path and speed (the threat); the videos, Transfer and route b show the same actors with an Ego that
    brakes. A spec with map.scene drives the logged path of that NuRec scene. The plan is the launcher's DRY_RUN=1: the
    same checks, then each step that it would take. Needs [stages.scenario] enabled = true (PhysicalAiAutoScenario),
    deployed from the code of this checkout."""
    given = lib_launch.run_refs(kinds.given(), {"NUREC_RUN": "nurec"})  # the bare run ID, as launch alpasim sends
    return runner.launch(lib.LAUNCHER, {"SCENARIO": str(spec), **given}, yes=yes, env=env)


def _videos(v: dict, clean: bool | None, secret: bool) -> str:
    """show's videos line: what the braking Ego met (on PhysicalAI-AV data, only whether it crashed)."""
    refused = "Transfer and route b refuse this preview (change the spec and preview it again)"
    s = v.get("shown")
    if secret:
        return "no crash" if clean else f"a crash, or a preview made before the videos' Ego brakes: {refused}"
    if not isinstance(s, dict):
        return f"no shown block (a preview made before the videos' Ego brakes): {refused}"
    brakes = "the Ego does not brake" if s.get("t_brake_s") is None else f"the Ego brakes at {s['t_brake_s']:g} s"
    if s.get("collision") is not None:
        return f"{brakes} and still meets {s['collision']} at {s.get('t_collision_s')} s: {refused}"
    gap = "-" if s.get("min_gap_m") is None else f"{s['min_gap_m']:g} m"
    return f"{brakes}; min gap {gap}, no crash"


@command(group, kind=READ)
@click.argument("run", metavar="RUN")
@json_option
def show(env, run: str, as_json: bool) -> int:
    """A preview run: its verdict, its files, its inputs and the next steps.

    RUN: the RUN_ID that preview printed, or scenario/RUN_ID. Each file of the run folder must be there and parse
    (JSON, XML, MP4, PNG; the CSV and the logs not empty). The verdict measures an Ego that keeps its path and speed
    (the threat); the videos line says what the videos' Ego, which brakes, met. The next steps are plans: Transfer,
    AlpaSim on the NuRec scene (map.scene) and Cosmos 3 camera views (scenario.route b), with a warning when the
    verdict does not keep the preview; Transfer and route b only when the videos show no crash. A preview of
    PhysicalAI-AV data prints its label, no measured value. Exits 0 when the run SUCCEEDED and every file parses,
    else 1."""
    doc = lib.show(Reader(aws.session(env)), run)
    if as_json:
        print_json(doc, masked=True)
        return 0 if doc["ok"] else 1
    v = doc["verdict"]
    lines = [f"{lib.STAGE}/{doc['run_id']} {doc['name'] or '-'}: {doc['status'] or 'no status'}  {doc['run_uri']}"]
    if doc["failure"]:
        lines.append(f"  failure: {doc['failure']}")
    if v:
        lines.append(f"  verdict: {v.get('label')} ({'kept' if v.get('keep') else 'not kept'}), kind {v.get('kind')}")
        if doc["confidential"]:
            lines.append(
                f"  {v.get('events_started')} events started; PhysicalAI-AV data: the measured values stay in the "
                "run folder (pai ui, the desktop)"
            )
        else:

            def num(k: str, unit: str) -> str:
                return "-" if v.get(k) is None else f"{v[k]:g} {unit}"

            starts = ", ".join(f"{e} {t:g} s" for e, t in (v.get("event_starts") or {}).items()) or "-"
            lines.append(
                f"  min gap {num('min_gap_m', 'm')}, min TTC {num('min_ttc_s', 's')} at {num('t_min_ttc_s', 's')}"
            )
            lines += [f"  events: {starts}", f"  reason: {v.get('reason')}"]
        if v.get("missed_events"):
            lines.append(f"  missed events: {', '.join(v['missed_events'])}")
        lines.append(f"  videos: {_videos(v, doc['videos_clean'], doc['confidential'])}")
    bad = [f for f in doc["files"] if f["problem"]]
    lines.append(f"files: {len(doc['files']) - len(bad)} of {len(doc['files'])} parse")
    lines += [f"  FAIL {f['path']}: {f['problem']}" for f in bad]
    lines += [f"input: {e.get('name')} {e.get('uri')}" for e in doc["inputs"]]
    lines += [f"parent: {p.get('stage')}/{p.get('run_id')}" for p in doc["parents"]]
    click.echo(mask.for_terminal("\n".join(lines)))
    for route, line in doc["next"] if doc["ok"] else ():
        click.echo(f"next ({route}): {line}")
        if not v.get("keep"):
            click.echo(
                f"  WARN {route}: the verdict is {v.get('label')}, not kept: the preview did not do what the spec "
                "expects; change the spec and preview it again first",
                err=True,
            )
    return 0 if doc["ok"] else 1


COMMANDS = (group,)
