"""`runs`: read runs and Batch jobs, forward a service run's port, cancel and repair a run.

Reads only, inside core.prefixes, except cancel and repair. compare writes its local folder, and forward opens an SSM
session to a run that bills already. Text from S3, Batch and Logs comes from machines that ran model code, so every
line goes through core.mask."""

from __future__ import annotations

import shutil
import socket
import sys

import click

from pipeline_cli.core import aws, hints, kinds, mask, prefixes, runner
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import follow
from pipeline_cli.lib import forward as lib_forward
from pipeline_cli.lib import jobs as lib_jobs
from pipeline_cli.lib import runs as lib_runs
from pipeline_cli.lib import scene_tracks as lib_tracks
from pipeline_cli.lib.reader import Reader

group = click.Group(
    "runs",
    help="Read runs (status, run.json, log, files, lineage, the tracks of a NuRec scene), watch one to its end, "
    "compare two transfer runs, diff two runs' records, read the data lake's Batch jobs, open the port "
    "forward to a service run, and cancel or repair one run.",
)

_lake = click.option(
    "--lake",
    is_flag=True,
    help="From the data-lake region instead of the artifacts bucket: the data lake, or the restricted "
    "bucket for its stages (" + ", ".join(lib_runs.layout.RUN_DIRS["restricted"]) + "). The "
    "runs of " + ", ".join(lib_runs.layout.RUN_DIRS["datalake"]) + " are read there without it.",
)
_ref = click.argument("ref", metavar="STAGE/RUN_ID")


def _where(lake: bool, d: str | None = None) -> str:
    return lib_runs.run_where(d, lake)


def _echo(*lines: str) -> None:
    if lines:
        click.echo(mask.for_terminal("\n".join(lines)))


def _note(r: dict) -> str:
    """What a run's line of `runs list` adds to its status."""
    if r.get("waiting"):
        cancel = hints.cmd(["runs", "cancel", f"{r['dir']}/{r['run_id']}"]) if r.get("unstarted") else ""
        return r["waiting"] + (f"; clean it up: {cancel}" if cancel else "")
    if r.get("overdue"):
        return f"past its {r['limit_min']} min limit (it may be stuck)"
    if r.get("running_s") is not None:
        return f"{r['running_s'] // 60} of {r['limit_min']} min"
    if r.get("relaunched_as"):
        return f"relaunched as {r['relaunched_as']}"
    return r.get("failure_phase") or ""


@command(group, kind=READ, name="list")
@click.argument("d", metavar="[DIR]", required=False)
@click.option(
    "--since",
    metavar="DATE",
    type=click.DateTime(["%Y-%m-%d"]),
    help="Only runs from this UTC day on (YYYY-MM-DD); with DIR. It also bounds the status partitions read.",
)
@click.option(
    "--status",
    type=click.Choice(lib_runs.LIST_STATUSES),
    help="Only runs in this status; with DIR. failed also takes timed out and aborted runs.",
)
@click.option(
    "--param",
    "params",
    metavar="KEY=VALUE",
    multiple=True,
    help="Only runs whose run.json params hold KEY with VALUE (a string as it is, any other value as JSON: true, 3); "
    "with DIR. Give it again for more: a run matches each.",
)
@_lake
@kinds.json_option
def list_(env, d: str | None, since, status: str | None, params: tuple[str, ...], lake: bool, as_json: bool) -> None:
    """The runs of DIR, newest first; without DIR every stage with its runs by state and its newest run.

    A run comes from its status record (catalog/status/ in the data lake) or, without one, from its folder
    (runs/stage=DIR/). A final status record is the answer: no run.json is read and no backend is
    asked. Any other run's status is merged from its run.json, its Step Functions execution, its direct EC2
    instance or its Batch job; a running run shows its minutes against its stage's time limit. An allocated run (a
    launch or a pipeline reserved its run ID; no compute yet) is not running: it says what it waits for, and a run
    that will not start gets its `runs cancel`. --param also reads the run.json of each run that a final status record
    lists."""
    reader, where = Reader(aws.session(env)), _where(lake, d)
    if d is None and (since or status or params):
        raise click.UsageError("--since, --status and --param need a DIR (a stage)")
    want = [lib_runs.param_pair(p) for p in params]  # pairs: a KEY given twice keeps both (a run matches each)
    if d is None:
        rows = reader.overview(where)
        if as_json:
            kinds.print_json({"bucket": where, "dirs": rows}, masked=True)
            return
        width, lines = max((len(r["dir"]) for r in rows), default=0), []
        for r in rows:
            counts = ", ".join(f"{n} {s}" for s, n in sorted(r["states"].items())) or "-"
            new = r["newest"]
            lines.append(
                f"{r['dir']:<{width}}  {r['runs']:>4}{'+' if r['truncated'] else ' '} run"
                f"{'' if r['runs'] == 1 else 's'}  {counts}  newest: "
                + (f"{new['run_id']} {new['status']} {new['time'] or '-'}" if new else "-")
            )
        _echo(*(lines or [f"no runs/ folders in the {'data lake' if lake else 'artifacts bucket'}"]))
        return
    day = since.date().isoformat() if since else None
    rows = reader.runs(d, where, day, status)
    if want:
        rows = reader.with_params(rows, where, want)
    notes = reader.list_notes(d, where, day)  # the same listing as runs(): with --since, only its days
    if as_json:
        kinds.print_json({"bucket": where, "dir": d, "runs": rows, "notes": notes}, masked=True)
        return
    _echo(*(f"{r['time'] or '-':<20}  {r['status']:<11}  {r['run_id']}  {_note(r)}".rstrip() for r in rows))
    if not rows:
        _echo("no runs for these filters" if since or status or want else f"no runs in runs/{d}/ or runs/stage={d}/")
    for n in notes:
        click.echo(n, err=True)


@command(group, kind=READ)
@_ref
@click.option(
    "--causes",
    is_flag=True,
    help="An alpasim-batch run only: instead of run.json, each launch that did not end OK with its cause "
    "and line, from the batch's runs.json (JSON; no metric value).",
)
@click.option(
    "--own",
    is_flag=True,
    help="An alpasim-batch run only: instead of run.json, the batch's own measures (comfort against the log, not "
    "AlpaSim's metrics; advisory) per driver and measure, from the batch's runs.json (JSON; on "
    "PhysicalAI-AV or NVIDIA scenes without the values: pai ui shows them).",
)
@_lake
def show(env, ref: str, causes: bool, own: bool, lake: bool) -> None:
    """Print one run's run.json.

    The lineage record of the run_id=… output=… line a run prints, in the run's folder:
    runs/stage=STAGE/dt=…/run_id=RUN_ID/. STAGE/RUN_ID can also be that folder or the RUN_URI= line of a launch. A
    search writes no run.json: it prints the search's status and its result file (result.json or search_result.json).
    A search embed adds `progress`, from the progress.json that the job replaces after each group of clips: done of
    total new clips, skipped, refused, left, clips_per_min and, while it runs, eta (the estimated end, UTC); stderr gets
    it as one `embed: …` line, and after a stop the clips left, which the next pai search embed takes.
    A search eval on PhysicalAI-AV data (an imported copy's clip too) prints its result without the scores: pai ui
    shows them. A run of the artifacts bucket adds `tagged`: true when the end of the run tagged its objects with their
    PII class, false when it did not, "n/a" for a run without that field. stderr gets the run's identity: the first 12
    characters of identity.sha256, and complete, or incomplete with the unresolved parts. For an alpasim-batch run it
    also gets the launches that did not end OK, counted by cause (launch_causes), and with --reuse the launches that
    it took from an earlier batch (reuses k launches of alpasim-batch/<run-id>). --causes prints each such launch
    instead: {run, counts, launches: [{n, label, scene, driver, repeat, run_id, status, cause, line, scene_data}]};
    line is log text of the launch (untrusted). --own prints the batch's own measures, the comfort of each driver
    against the logged path over the same scored windows (from the GPU host's rollout-facts.json; advisory, no gate
    reads them): {run, confidential, note, rows: [{driver, traffic, renderer, measure, scenarios, rollouts, values}]};
    a batch on PhysicalAI-AV or NVIDIA scenes (or without a library: fail closed) prints no values."""
    d, run_id = prefixes.parse_ref(ref)
    if causes and own:
        raise click.UsageError("--causes and --own: give one")
    if (causes or own) and (d != "alpasim-batch" or lake):
        raise click.UsageError(f"--{'causes' if causes else 'own'} reads an alpasim-batch run of the artifacts bucket")
    reader = Reader(aws.session(env))
    if causes:
        kinds.print_json(lib_runs.batch_launch_causes(reader, run_id), masked=True)
        return
    if own:  # R-CONF: the values only for a batch on operator data
        kinds.print_json(lib_bench.redact(lib_bench.batch_own(reader, run_id)), masked=True)
        return
    where = _where(lake, d)
    doc = lib_bench.redact_record(reader, where, d, reader.run_json(where, d, run_id))  # R-CONF: a search eval
    tagged = reader.run_tagged(d, run_id)
    kinds.print_json(doc if tagged is None or not isinstance(doc, dict) else {**doc, "tagged": tagged}, masked=True)
    for line in (
        lib_runs.identity_line(doc),
        lib_runs.launch_causes_line(doc),
        lib_runs.reuse_line(doc),
        lib_runs.progress_line(doc),
    ):
        if line:
            click.echo(line, err=True)


@command(group, kind=READ)
@_ref
@click.option("--tail", is_flag=True, help="The last MiB: the default for a log (.log, .out, .err).")
@click.option("--head", is_flag=True, help="The first MiB: the default for any other text file.")
@click.option(
    "--follow",
    "follow_",
    is_flag=True,
    help="From the last MiB, print the log as it grows until the run ends (Ctrl-C stops following only); "
    "exit 0 when it succeeded, 1 when not.",
)
@click.option(
    "--file",
    "name",
    metavar="NAME",
    help="Another text file of the run's folder instead of the runner log: its path there, as pai runs files lists "
    "it (train.log, aux.log). On a run on PhysicalAI-AV data only the runner log and the logs without "
    "result values (NuRec's train.log and aux.log, AlpaSim's image-build.log); the refusal names them.",
)
@_lake
@kinds.json_option
def logs(
    env, ref: str, tail: bool, head: bool, follow_: bool, name: str | None, lake: bool, as_json: bool
) -> int | None:
    """Print a run's runner log: <stage>.log in its folder (a search's query.log or embed.log), or with --file another
    text file of the folder.

    One read of at most 1 MiB: the end of a log (from its first whole line), or its start with --head; any other text
    file from its start, or its end with --tail. stderr says when the file is longer. --follow attaches to a run on
    any path: a Step Functions run adds its states and ends with the execution's status, error and cause; any other
    run ends when its run.json is written or its instance, job or execution ended. Until the run writes, --follow
    waits for the log. STAGE/RUN_ID can also be the run's folder or RUN_URI=. On a run on PhysicalAI-AV data (or
    whose sources do not read, or without its run.json yet) AlpaSim's result lines (its aggregated metrics and eval
    tables) are one withheld line each block, and --file reads only the runner log and the logs without result
    values: pai ui shows the rest."""
    if head and (tail or follow_):
        raise click.ClickException(f"--head reads the start of the file: drop {'--tail' if tail else '--follow'}")
    d, run_id = prefixes.parse_ref(ref)
    where = _where(lake, d)
    reader = Reader(aws.session(env))
    if follow_:
        if as_json or name:
            raise click.ClickException(
                f"--follow follows the runner log as text: drop {'--json' if as_json else '--file'}"
            )
        f = follow.Follow.run(reader, where, d, run_id, prefixes.TEXT_MAX)
        return follow.until_end(f, click.echo).exit
    key, confidential = follow.log_target(reader, where, d, run_id, name)
    tail = tail or (not head and key.endswith((".log", ".out", ".err")))  # a log's end, as pai ui opens it
    try:
        t = reader.text(where, key, tail)
    except Exception as e:
        if aws.code(e) == "NoSuchKey":
            files = hints.cmd(["runs", "files", f"{d}/{run_id}"], lake=True if lake else None)
            why = f"{files} lists the run's files" if name else None
            raise click.ClickException(f"no {key} ({why or _no_log_why(reader, where, d, run_id)})") from None
        raise
    read, text = len(t["text"].encode()), t["text"]
    if tail and t["truncated"]:  # the read may start inside a result line's values (--follow skips it too)
        text = text.partition("\n")[2]
    # R-CONF: a PhysicalAI-AV run's result lines stay in the log (flywheel-ops D9).
    t["text"] = mask.results(
        text,
        confidential,
        follow.WITHHELD,
        inside=bool(tail and t["truncated"]),  # a read of the end may start inside a table
    )
    if as_json:
        kinds.print_json(t, masked=True)
        return
    click.echo(mask.for_terminal(t["text"]), nl=not t["text"].endswith("\n"))
    if t["truncated"]:
        click.echo(
            f"({'last' if tail else 'first'} {read:,} of {t['size']:,} bytes; "
            f"with {'--head for the start' if tail else '--tail for the end'})",
            err=True,
        )


def _no_log_why(reader, where: str, d: str, run_id: str) -> str:
    """Why a run has no runner log, in the words of the run page."""
    try:
        doc = reader.run_json(where, d, run_id)
        status = doc.get("status") if isinstance(doc, dict) else None
    except Exception:  # noqa: BLE001  only the words of the error: the run.json read stays the other commands' job
        status = None
    if lib_runs.state(status if isinstance(status, str) else None) in ("ok", "failed", "caution"):
        return "the run ended: its runner did not upload one"
    return "the runner writes it while it runs"


@command(group, kind=READ)
@click.argument("ref", metavar="REF")
@click.option(
    "--timeout",
    type=click.IntRange(min=0),
    metavar="SECONDS",
    help="Stop watching after SECONDS: the end line says RUNNING, exit 124, and the run goes on. 0: one "
    "look (attach, then end).",
)
@_lake
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print each line as one JSON object (JSON Lines): ts, ref, event, status, detail, exit, next, progress "
    "(a search embed's counts, else null).",
)
def watch(env, ref: str, timeout: int | None, lake: bool, as_json: bool) -> int:
    """Watch a run to its end: one line per event, the end line last, the result as the exit code.

    REF is STAGE/RUN_ID, the run's folder or RUN_URI=, or an execution's name or ARN (a pipeline's). Each line is
    `<time> <ref> <event> <detail>`, one read every 20 s, no log lines (pai runs logs REF): attach (always first: the
    status now, its minutes, the newest state and phase, no history, so a watch started again repeats nothing),
    state (a Step Functions state, or the run's status), phase (a runner's [PHASE …] line, when it changes), progress
    (a search embed's new clips done of all, its rate and estimated end after each group of clips, and at its end the
    clips left), wait (no GPU capacity yet, or the run is allocated), relaunch, child (a loop's or Map's child), warn
    (a read failed, or the status is not known yet) and end (always last: the status, exit=, the failed phase, error
    and cause, and next=, the read to run next).

    Exit 0 when the run succeeded; 1 when it ended any other way (failed, timed out, aborted, cancelled); 3 after 10
    failed reads in a row; 124 when it still runs at --timeout; 130 on Ctrl-C. After 3, 124 and 130 the run goes on.
    A REF that names no run or execution is refused before any line (exit 1)."""
    f = follow.target(Reader(aws.session(env)), ref, lake)
    form = follow.record if as_json else follow.line
    return follow.watch(f, lambda e: click.echo(form(f.label, e)), timeout)


SSM_PLUGIN = (
    "https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html"
)


def _port_busy(port: int) -> bool:
    """Whether 127.0.0.1:port is taken. SO_REUSEADDR as the plugin's listener, so TIME_WAIT sockets do not count."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


@command(group, kind=READ)
@_ref
@click.option(
    "--local-port",
    type=click.IntRange(1024, 65535),
    metavar="PORT",
    help="The port on this computer (default: "
    + ", ".join(f"{p['local']} for {d}" for d, p in lib_forward.FORWARDS.items())
    + "; pai ui listens on 8765).",
)
def forward(env, ref: str, local_port: int | None) -> None:
    """Open the SSM port forward to a service run that serves, until Ctrl-C.

    STAGE/RUN_ID is a run of nurec-serve or alpasim-env. It refuses a run that does not run, a service that is not
    ready yet or has ended, and a Spot relaunch that does not serve yet, each with the reason. It takes the run's
    instance (relaunched_as after a Spot relaunch), the region of the read and the stage's port, then runs
    `aws ssm start-session` with AWS-StartPortForwardingSession and your credentials: the service's port on localhost
    of this computer (--local-port), until Ctrl-C. It needs the Session Manager plugin of the AWS CLI. It starts no compute: the run
    bills already, and its idle stop and billing guard still end it. Stop the forward when your client is done."""
    d, run_id = prefixes.parse_ref(ref)
    if not shutil.which("session-manager-plugin"):
        raise click.ClickException(
            f"session-manager-plugin not found: install the Session Manager plugin ({SSM_PLUGIN})"
        )
    t = lib_forward.target(Reader(aws.session(env)), d, run_id)
    local = local_port or lib_forward.FORWARDS[d]["local"]
    if _port_busy(local):
        raise click.ClickException(f"127.0.0.1:{local} is in use on this computer: give --local-port")
    click.echo(f"{d}/{run_id}: port {t['port']} of {t['instance_id']} on 127.0.0.1:{local} here, until Ctrl-C")
    click.echo(f"then the client: {lib_forward.client(d, local)}")
    runner.exec_(lib_forward.argv(t, local), {}, env)


@command(group, kind=READ)
@_ref
@_lake
@kinds.json_option
def files(env, ref: str, lake: bool, as_json: bool) -> None:
    """List what a run wrote in its folder: each object's size, time and key (names only, no content).

    The folder is runs/stage=STAGE/dt=…/run_id=RUN_ID/; STAGE/RUN_ID can also be that folder or RUN_URI=."""
    d, run_id = prefixes.parse_ref(ref)
    ls = Reader(aws.session(env)).run_files(_where(lake, d), d, run_id)
    if as_json:
        kinds.print_json(ls, masked=True)
        return
    prefix = ls["prefix"]
    _echo(*(f"{o['size']:>14,}  {o['modified'] or '-'}  {o['key'][len(prefix) :]}" for o in ls["objects"]))
    if not ls["objects"]:
        _echo(f"nothing under {prefix}")
    if ls["truncated"]:
        click.echo(
            f"(not every object: the first {prefixes.MAX_LIST:,}, then the files at the top of the folder and the first "
            f"{prefixes.SUB_LIST:,} of each folder after them)",
            err=True,
        )


TRACK_ROWS = 20  # the text rows of `runs tracks` (largest views first)


@command(group, kind=READ)
@_ref
@click.option(
    "--camera",
    metavar="CAMERA",
    help="The camera to look through (camera_front_wide_120fov, …; the scene's cameras are listed without it): each "
    "track that it sees, at its largest view.",
)
@click.option(
    "--at",
    type=click.FloatRange(min=0),
    metavar="SECONDS",
    help="With --camera: the tracks that it sees this many seconds after time 0 (a nurec-render run: the first frame "
    "of its video; a nurec run: the camera's first frame of the scene).",
)
@kinds.json_option
def tracks(env, ref: str, camera: str | None, at: float | None, as_json: bool) -> None:
    """List the cuboid tracks of a NuRec scene and what one camera sees of them, to pick tracks to harvest.

    STAGE/RUN_ID is a nurec run (its scene) or a nurec-render run (the scene that it rendered). Without --camera: every
    track with its class, time span and motion. --camera: each track that the camera sees, at its largest view over
    the scene. --camera --at: the tracks in view at that time. A view row: track ID, class, distance, bearing, part of
    the frame that its box covers, and fit: whole (the box is in the frame and large enough for Asset Harvester's
    view checks), small or cut (part of the box is outside the frame). Reads two JSON members of the scene by range,
    in memory: the scene stays in the bucket. The last line is the plan of a harvest of the whole views on the scene's
    nurec run (pai launch nurec --harvest --nurec-run … --harvest-tracks …): no retraining."""
    d, run_id = prefixes.parse_ref(ref)
    doc = lib_tracks.tracks(Reader(aws.session(env)), d, run_id, camera, at)
    if as_json:
        kinds.print_json(doc, masked=True)
        return
    if camera is None:
        click.echo(mask.for_terminal("cameras: " + " ".join(doc["cameras"])), err=True)
    else:
        click.echo(mask.for_terminal(f"time 0: {doc['time_zero']}"), err=True)
    lines = lib_tracks.ST.text(doc)
    _echo(*lines[:TRACK_ROWS])
    if len(lines) > TRACK_ROWS:
        click.echo(f"… {len(lines) - TRACK_ROWS} more (--json lists every track)", err=True)
    hint = lib_tracks.harvest_hint(doc)
    if hint:
        click.echo(f"harvest these whole views (a plan, no retraining): {hint}", err=True)


_BUCKET_WORD = {"lake": " (data lake)", "restricted": " (restricted bucket)"}


def _run_ref(x: dict) -> str:
    return f"{x['dir']}/{x['run_id']}" + _BUCKET_WORD.get(x.get("b"), "")


def _levels(levels: list[dict], sign: str) -> list[str]:
    """Lineage levels up (-1 …) or down (+1 …), one line per run."""
    out = []
    for n, level in enumerate(levels, 1):
        out += [
            f"  run {sign}{n}  {_run_ref(r)}  {r.get('status') or '-'}" + (f"  via {r['via']}" if r.get("via") else "")
            for r in level["runs"]
        ]
        if level["total"] > len(level["runs"]):
            out.append(f"  run {sign}{n}  … {level['total'] - len(level['runs'])} more")
    return out


TIME_LINES = 30  # runs per part of the `lineage --time` text (--json has them all)


def _time_rows(rows: list[dict], sign: str) -> list[str]:
    """One line per run of `lineage --time`."""
    out = []
    for r in rows[:TIME_LINES]:
        at = "run" if r.get("depth") == 0 else f"run {sign}{r.get('depth') or 1}"
        inst = f"{r['instance_type']} {r['market'] or 'market unknown'}" if r["instance_type"] else "no instance"
        gpus = f"  {r['gpus']} GPU{'' if r['gpus'] == 1 else 's'}" if r["gpus"] else ""
        out.append(
            f"  {at}  {r['run']}{_BUCKET_WORD.get(r['b'], '')}  {r.get('status') or '-'}  {inst}{gpus}  "
            + (lib_runs.duration_text(r["duration_s"]) if r["duration_s"] is not None else "no recorded time")
            + (f"  attempt {r['attempt']} (earlier attempts not counted)" if (r["attempt"] or 0) > 1 else "")
            + (f"  via {r['via']}" if r.get("via") else "")
        )
    if len(rows) > TIME_LINES:
        out.append(f"  … {len(rows) - TIME_LINES} more (--json)")
    return out


def _time(g: dict) -> list[str]:
    """The text of `lineage --time`."""
    up = len(g["runs"]) - 1
    lines = [
        f"{g['run']}: the time of the run"
        + (f" and of the {up} run(s) that its inputs came from" if up else "")
        + " (run.json; no price)",
        *_time_rows(g["runs"], "-"),
        "by stage:",
        *(f"  {s['stage']}  {lib_runs.time_line(s)}" for s in g["by_stage"]),
        f"total: {lib_runs.time_line(g['total'])}",
    ]
    if g["truncated"]:
        lines.append(
            f"  the walk stopped at {lib_runs.TIME_DEPTH} levels or {lib_runs.TIME_RUNS_MAX} runs: the total "
            "leaves out the runs past it"
        )
    if g["readers"]:
        lines += [
            f"read by ({len(g['readers'])} run(s), one stage down):",
            *_time_rows(g["readers"], "+"),
            f"readers' total: {lib_runs.time_line(g['readers_total'])}",
        ]
    if g["readers_truncated"]:
        lines.append(
            f"  a stage's run list stopped at {lib_runs.MAX_RUNS:,} runs (the newest) or the readers at "
            f"{lib_runs.TIME_RUNS_MAX:,}: the readers' total may leave out older readers"
        )
    lines.append(
        "the cost: each type's hours times its hourly price for the purchase option and region (docs/"
        "cost-model.md); a scene: the total of its NuRec run and the readers' total (its AlpaSim launches)"
    )
    return lines


@command(group, kind=READ)
@_ref
@_lake
@click.option(
    "--time",
    "with_time",
    is_flag=True,
    help="The time instead: of the run and of every run that its inputs came from, then of the runs that "
    "read it, each with its instance type, purchase option, GPUs and duration (run.json), and the "
    "instance-hours and GPU-hours by stage and in total. No price.",
)
@kinds.json_option
def lineage(env, ref: str, lake: bool, with_time: bool, as_json: bool) -> None:
    """What a run read and wrote: its inputs, models and images and the runs it read from (3 stages up), its outputs
    (only where its stage's job writes: its own run folder, a caption's or anonymisation's data lake place, an
    extraction's or NCore conversion's run_id=<run>/ folder, an NCore export's copy) and the runs that read from it
    (3 stages down), from run.json's parents, inputs and outputs.

    With --time, the time of the run and of all the runs that its inputs came from (a library batch: each launch and
    what it read), then of the runs that read it (one stage down): a NuRec run's AlpaSim launches, so a scene costs
    its total and its readers' total. The duration is the runner's time of the attempt that wrote run.json: the
    instance's boot, the time to its stop and earlier attempts are not in it."""
    d, run_id = prefixes.parse_ref(ref)
    if with_time:
        t = Reader(aws.session(env)).lineage_time(_where(lake, d), d, run_id)
        if as_json:
            kinds.print_json(t, masked=True)
        else:
            _echo(*_time(t))
        return
    g = Reader(aws.session(env)).lineage(_where(lake, d), d, run_id)
    if as_json:
        kinds.print_json(g, masked=True)
        return
    _echo(
        f"{_run_ref(g['self'])}: {g['self']['status'] or '-'}",
        "read:",
        *(f"  input  {x['name'] or '-'}  {x['uri']}" for x in g["inputs"]),
        *(f"  model  {m['name']}" + (f"@{m['revision']}" if m["revision"] else "") for m in g["models"]),
        *(f"  image  {i['ref']}" for i in g["images"]),
        *_levels(g["up"], "-"),
        "wrote:",
        *(f"  output  {x['name'] or '-'}  {x['uri']}" for x in g["outputs"]),
        *_levels(g["down"], "+"),
    )


@command(group, kind=READ)
@click.argument("run_a", metavar="RUN")
@click.argument("run_b", metavar="RUN")
@click.option(
    "--out",
    "OUT",
    type=kinds.AbsPath(file_okay=False),
    help="The local folder for compare.md and the videos [default: build/transfer-compare/<A>-vs-<B>/ in the "
    "checkout]. Sends OUT.",
)
def compare(env, run_a: str, run_b: str, **_options) -> int:
    """A/B of two finished transfer runs (launch transfer or launch cosmos3-transfer): a side-by-side mp4 per clip and
    preset both ran, and compare.md (prompt, controls, model, timings, guardrails, quality gate), in a local folder.

    RUN is the RUN_ID a launch printed, optionally after transfer/ or cosmos3/, or the run's folder or RUN_URI=. Reads with your credentials and uploads nothing (aws s3 cp from the artifacts bucket to the folder,
    then ffmpeg; bin/transfer_compare.py). Refuses, before it reads any output, a run whose inputs are PhysicalAI-AV
    (an imported copy under source=physicalai-av, a synced variant of such a run) and, fail closed, a run with a
    data_licence note whose inputs name no source (mp4 files or an NCore sequence put under datasets/): compare those
    on the desktop, where their outputs stay. Clips of your drives under clips/source=<own source>/ (data sync-clips)
    and NCore copies of your drives (data ncore-export, data sync-ncore) compare."""
    return runner.run(
        [sys.executable, "-I", "bin/transfer_compare.py"], {"RUNS": f"{run_a} {run_b}", **kinds.given()}, env
    )


@command(group, kind=READ)
@click.argument("ref_a", metavar="REF")
@click.argument("ref_b", metavar="REF")
@_lake
@kinds.json_option
def diff(env, ref_a: str, ref_b: str, lake: bool, as_json: bool) -> None:
    """What differs between two runs' records, and whether one change explains it.

    Reads the two run.json files only, no output and no result value, so it works on runs over PhysicalAI-AV too. REF
    is STAGE/RUN_ID, the run's folder or RUN_URI=; any stage, an alpasim-batch too. One row per changed field: the
    request (each parameter), the harness (the digests of the deployed scripts and pins, the AlpaSim patches), params,
    the inputs' versions, models, components, images, compute (instance type, GPUs) and, for a batch, its library
    (name, version, sha256), scene set (the sha256 of its scenes' bytes) and split (sha256, set, seal). Each row is a
    change, follows (a value that the request or the harness sets, for example a runner's param or the input that a
    run ID names; a change when neither changed or a run records no request, as an alpasim-batch) or set (the
    evaluation set). The last line is the verdict: `attributable: yes (1 change: …)`, `confounded: N changes (…)`,
    `not comparable: …` (another stage, library, scene set or split) or `no change`; each exits 0 (--json: `verdict`).
    stderr notes an incomplete identity (an equal value in an unresolved part can hide a change) and a library batch
    without a scene set (its scenes' bytes are not compared)."""
    d = lib_runs.diff(Reader(aws.session(env)), ref_a, ref_b, lake)
    if as_json:
        kinds.print_json(d, masked=True)
        return
    _echo(
        *(f"{s}  {d[s]['ref']}  {d[s]['status'] or '-'}  {d[s]['identity_line']}" for s in ("a", "b")),
        *(
            f"{r['role']:<7}  {'.'.join(filter(None, (r['part'], r['name'])))}: {r['a'] or '-'} -> {r['b'] or '-'}"
            for r in d["rows"]
        ),
        d["line"],
    )
    for n in d["notes"]:
        click.echo(mask.for_terminal(n), err=True)


@command(group, kind=READ)
@click.option("--queue", type=click.Choice(sorted(lib_jobs.QUEUES)), help="One queue [default: every queue].")
@kinds.json_option
def jobs(env, queue: str | None, as_json: bool) -> None:
    """The data lake's Batch jobs of the last 7 days, newest first: QC, split and probe (ingest), anonymise, caption,
    the recording job and NCore conversions (recording) and the dataset import's array jobs, each with what it read."""
    reader, rows, off = Reader(aws.session(env)), [], []
    for q in [queue] if queue else sorted(lib_jobs.QUEUES):
        js = reader.jobs(q)
        if js is None:
            off.append(f"{q} jobs off ({lib_jobs.QUEUE_GATES[q]})")
            continue
        rows += [{**j, "kind": reader.job_kind(q, j)} for j in js]
    rows.sort(key=lambda j: j["created"] or "", reverse=True)
    if as_json:
        kinds.print_json({"jobs": rows, "off": off}, masked=True)
        return
    _echo(
        *(
            f"{j['created'] or '-'}  {j['status']}  {j['kind']}  {j['id']}  {j['name'] or '-'}"
            + (f"  {j['input']}" if j.get("input") else "")
            for j in rows
        )
    )
    if not rows:
        _echo("no jobs in the last 7 days")
    for line in off:
        click.echo(line, err=True)


@command(group, kind=READ)
@click.argument("job_id")
@kinds.json_option
def job(env, job_id: str, as_json: bool) -> None:
    """One Batch job of the data lake's queues (an array child as <job ID>:<index>): status, exit code, what it read,
    its environment (secrets redacted), console links and its last 1000 log lines. AlpaSim's result lines in them are
    withheld when the job's run is on PhysicalAI-AV data, or when it has no run or its sources do not read."""
    reader = Reader(aws.session(env))
    j = reader.job(job_id)
    if j.get("log"):  # R-CONF: the job's run decides, fail closed
        run = j.get("run")
        decide = (
            (lambda: follow.confidential_run(reader, lib_runs.run_where(run["dir"], lake=True), run["dir"], run["id"]))
            if run
            else True
        )
        j["log"] = mask.results(j["log"], decide, follow.JOB_WITHHELD, inside=True)  # the log's last lines
    if as_json:
        kinds.print_json(j, masked=True)
        return
    lines = [
        f"{j['id']}  {j['name'] or '-'}  {j['status']}" + (f"  {j['reason']}" if j["reason"] else ""),
        f"queue: {j['queue']} ({j['kind']})",
        f"created: {j['created'] or '-'}  started: {j['started'] or '-'}  stopped: {j['stopped'] or '-'}",
    ]
    if j["exit_code"] is not None or j["container_reason"]:
        lines.append(f"exit code: {j['exit_code']}" + (f"  {j['container_reason']}" if j["container_reason"] else ""))
    if j.get("input"):
        lines.append(f"input: {j['input']['name']} {j['input'].get('key') or j['input'].get('drive')}")
    if j.get("run"):
        lines.append("run: " + hints.cmd("runs show", f"{j['run']['dir']}/{j['run']['id']}", lake=True))
    lines += ["environment:", *(f"  {e['name']}={e['value']}" for e in j["environment"])]
    lines += [f"{k}: {u}" for k, u in j["console"].items()]
    if j.get("log_error"):
        lines.append(f"log: {j['log_error']}")
    elif j["log"] is not None:
        lines += [f"log (the last 1000 lines of {j['log_stream']} in {j['log_group']}):", j["log"]]
    _echo(*lines)


def _stop(what: str, ref: str, env, yes: bool) -> int:
    d, run_id = prefixes.parse_ref(ref)
    return runner.launch([*lib_runs.STOP_LAUNCHER, what], {"STAGE": d, "RUN_ID": run_id}, yes=yes, env=env.lake())


@command(group, kind=RUN)
@_ref
def cancel(env, ref: str, yes: bool) -> int:
    """Stop a run that has not ended (its compute) and write its status `cancelled`.

    The status record in the data lake (catalog/status/) names the compute: a Step Functions execution, a Batch job or
    an EC2 instance. The launcher stops each one (StopExecution, TerminateJob, TerminateInstances), waits until it
    ended, then writes `cancelled` with If-Match. A run of a stage state machine gets its execution (named by the run
    ID, on pai-auto-stage-<stage>, or pai-auto-caption or pai-auto-embed for launch caption and search embed) stopped
    first, so it ends ABORTED, with the Batch job that it waits on. It refuses a run that ended, and a running run
    whose record names no compute, so a `cancelled` record never hides running work. A HyperPod run needs its cancel
    marker first: the launcher prints the line. The plan is the launcher's DRY_RUN=1: the record and the compute that
    it would stop (reads only). STAGE/RUN_ID is the stage and the ULID run ID that the launch printed."""
    return _stop("cancel", ref, env, yes)


@command(group, kind=RUN)
@_ref
def repair(env, ref: str, yes: bool) -> int:
    """Finish what a run left open: its final status and the tags of its objects.

    A run that crashed after it wrote run.json gets its final status from it. A run of the artifacts bucket whose end
    did not tag its objects gets pai-pii=<its class> on every version under its folder and its checkpoints, then
    tagged=true. The register stays as it is (write-once). A run that is not final and has no run.json is left as it
    is: cancel it if its compute is gone. The plan is the launcher's DRY_RUN=1 (reads only)."""
    return _stop("repair", ref, env, yes)


COMMANDS = (group,)
