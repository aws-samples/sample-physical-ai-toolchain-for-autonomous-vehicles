"""`pipeline`: start the Step Functions pipelines and read their executions."""

import click

from pipeline_cli.commands.launch import scene_notes, start
from pipeline_cli.core import aws, hints, kinds, mask, prefixes, repo
from pipeline_cli.core.env import Env
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib import launch as lib
from pipeline_cli.lib import sfn
from pipeline_cli.lib.reader import Reader

group = click.Group("pipeline", help="Run the Step Functions pipelines and read their executions.")
_st = repo.stages()
_WAIT = click.option(
    "--wait/--no-wait",
    "WAIT",
    default=None,
    help="Follow the execution to its end, or (the default) return after the start with the "
    "`runs watch` command as the last line. Sends WAIT=1 / WAIT=0.",
)
_RUN_TAG = click.option(
    "--run-tag",
    "RUN_TAG",
    help="The label of the pipeline and its runs: in their records and "
    "the RunLabel cost-allocation tag of their jobs and instances. "
    "Sends RUN_TAG.",
)


@command(group, kind=RUN)
@click.option("--clip-id", "CLIP_ID", help="NuRec -> AlpaSim on a PhysicalAI-AV clip UUID. Sends CLIP.")
@click.option(
    "--dataset-s3",
    "DATASET_S3",
    help="NuRec -> AlpaSim on an NCore scene of your own, s3://<artifacts-bucket>/datasets/<scene>/. Sends SCENE.",
)
@click.option(
    "--clips",
    "CLIPS",
    multiple=True,
    help="Transfer every .mp4 under a "
    "clips/source=<s>/drive_id=<drive>/window=4s/ prefix, or these "
    "clip keys (repeat). Sends CLIPS, space-joined.",
)
@click.option(
    "--clip-ids",
    "CLIP_IDS",
    multiple=True,
    help="Transfer PhysicalAI-AV NCore clips, one per job (repeat). Sends CLIP_IDS, space-joined.",
)
@click.option(
    "--search-run",
    "SEARCH_RUN",
    help="Transfer the top --k clips of a saved search: the RUN_ID of "
    "`search query`, search-query/<run-id> or its RUN_URI=. Sends "
    "SEARCH_RUN=<run ID>.",
)
@click.option("--k", "K", help="Clips a search hands to Transfer, 1-20. Sends K.")
@click.option("--preset", "PRESET", help="Transfer presets, comma-separated (`launch presets transfer`). Sends PRESET.")
@click.option("--max-parallel", "MAX_PARALLEL", help="Transfer jobs at once. Sends MAX_PARALLEL.")
@click.option("--limit", "LIMIT", help="At most this many clips of --clips or --clip-ids. Sends LIMIT.")
@click.option(
    "--clips-per-job",
    "CLIPS_PER_JOB",
    help=f"Clips per Transfer job, 1-8; a job runs at most "
    f"{_st.TRANSFER_MAX_SAMPLES} samples (its clips x the presets). "
    "Sends CLIPS_PER_JOB.",
)
@click.option(
    "--ncore-control",
    "NCORE_CONTROL",
    type=click.Choice(_st.FORMATS["NCORE_CONTROL"].split("|")),
    help="The Transfer control of --clip-ids. Sends NCORE_CONTROL.",
)
@click.option(
    "--clips-seconds",
    "CLIPS_SECONDS",
    help="The scene of Transfer around each clip of the data lake of --clips or --search-run: 4-20 s "
    f"[default: {_st.TRANSFER_SECONDS}], inside its drive; a clip whose window is that long or longer runs as it is "
    "(4 on a 4 s clip). Sends CLIPS_SECONDS.",
)
@click.option("--epochs", "EPOCHS", help="NuRec training epochs. Sends EPOCHS.")
@click.option("--cameras", "CAMERAS", help="NuRec cameras, comma-separated. Sends CAMERAS.")
@click.option(
    "--driver",
    "DRIVER",
    help=f"The AlpaSim driver: {', '.join(_st.BATCH_DRIVERS)} (AlpaSim runs on Batch). Sends DRIVER.",
)
@click.option(
    "--reservation",
    "RESERVATION",
    help="Refused but none: the jobs run on GPU Batch, which takes no capacity reservation (the refusal names the "
    "`launch` commands that do). The pipeline also leaves [global] gpu_reservation of pai.toml unused.",
)
@_RUN_TAG
@_WAIT
def run(env: Env, yes: bool, **_) -> int:
    """NuRec -> AlpaSim on one clip or scene, or Transfer over clips, NCore clips or a saved search's top K
    (bin/pipeline-run.sh run). A search runs first as `search query ... --yes`; its plan here lists the clips and the
    job-hour cap. The start gives the pipeline its ID and each child its run ID (in the execution input) with their
    records; the execution is loop-<pipeline ID> or transfer-<pipeline ID>. The plan of --dataset-s3 on an NCore run's
    copy warns when that run's poses jitter."""
    given = kinds.given()
    notes = scene_notes(given.get("DATASET_S3"), env, yes) + ([] if yes else lib.clip_window_notes(given))
    return start(lib.pipeline_run_request, given, env=env, yes=yes, notes=notes)


def _improve_options(f):
    for r in reversed(lib.improve_rows()):  # the UI's improve-loop command reads the same rows
        if r.kind == lib.FLAG:
            f = click.option(r.flag, r.env, is_flag=True, default=None, help=r.help)(f)
            continue
        f = click.option(r.flag, r.env, type=click.Choice(r.choices) if r.choices else None, help=r.help)(f)
    return f


@command(group, kind=RUN)
@_improve_options
@click.option(
    "--scene-split",
    "SCENE_SPLIT",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="A drive,set,scene CSV: refuse training scenes of its validation and gold sets; with --search-run, "
    "the scenes of each hit's drive. Sends SCENE_SPLIT.",
)
@click.option(
    "--criteria",
    "CRITERIA",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="The verdict's criteria, declared before training (scripts/flywheel/criteria.example.yaml): each "
    "metric must be in the metric contract. Sends CRITERIA.",
)
@click.option(
    "--eval-library",
    "EVAL_LIBRARY",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="With --criteria: the held-out scenario library (a split, set validation or gold) of the criteria "
    "of scope heldout; its split is the default --scene-split. Sends EVAL_LIBRARY.",
)
@_RUN_TAG
@_WAIT
def improve(env: Env, yes: bool, **_) -> int:
    """The improve loop: AlpaSim (baseline) -> AlpaGym -> AlpaSim (trained) on the NVIDIA scenes of --mine-run or
    --search-run, which are reconstructed already (pai-auto-improve-loop). AlpaGym trains on NVIDIA scenes: the plan
    refuses a scene that the loop reconstructs (--clip-id, --dataset-s3) and a scene of this pipeline's NuRec
    (--nurec-run). The start gives the pipeline its ID and each child its run ID; the execution is
    improve-loop-<pipeline ID>.

    --reward or --reward-file (your terms, checked against the metric contract), --alpagym-overrides (the KL
    coefficient, the learning rate, the rollouts per prompt) and --init-alpagym-run (start from that run's weights; the
    baseline AlpaSim drives them too) go to AlpaGym, which records the resolved terms and its composed config.

    With --criteria the plan checks them (scripts/flywheel/verdict.py) and the loop gets a fifth run, its verdict:
    criteria.json before any child starts, then after the trained AlpaSim verdict.json with each criterion's target,
    measured value, N and PASS or FAIL (runs/stage=improve/). A FAIL verdict does not fail the execution. pipeline show
    prints the verdict's states; pai ui shows its values. The criteria of scope heldout are measured after the loop by
    `flywheel verdict EXECUTION --eval-library LIB`."""
    given = kinds.given()
    return start(lib.improve_request, given, env=env, yes=yes, notes=scene_notes(given.get("DATASET_S3"), env, yes))


@command(group, kind=RUN)
@click.argument("library", metavar="LIB", type=kinds.AbsPath(exists=True, dir_okay=False))
@click.option(
    "--baseline",
    metavar="RUN_ID|approved",
    help="An alpasim-batch run of the same library file, split seal and metric contract: the Report job "
    "evaluates the library's gate_policy against it (gate.json). Refused before the start when they "
    "differ. approved: the newest PASS or GO batch of this library file that an approval of the Flywheel "
    "registry names as its evidence, run on the deployed harness. Sends BASELINE=<run ID>.",
)
@click.option(
    "--max-parallel",
    "MAX_PARALLEL",
    type=click.IntRange(1, _st.LIBRARY_MAX_PARALLEL),
    help=f"Launches at once (default 2, at most {_st.LIBRARY_MAX_PARALLEL} and at most the runner slots, "
    "[stages.orchestration] max_running). Sends MAX_PARALLEL.",
)
@click.option(
    "--no-canary",
    "NO_CANARY",
    is_flag=True,
    help="Start every launch at once (by default launch 1 runs "
    "alone and the others start after it SUCCEEDED with "
    "metrics). Sends NO_CANARY=1.",
)
@click.option(
    "--reuse",
    "REUSE",
    metavar="RUN_ID",
    help="An alpasim-batch run of the same library file, split seal, metric contract and deployed harness: "
    "the new batch takes its launches that ended OK as they are and runs only the others (the plan "
    "prints how many; Expand and the Report job check the reused ones again). A launch whose cause is "
    "the scene's data will fail again: skipped. Sends REUSE=<run ID>.",
)
@click.option(
    "--include-deterministic",
    "INCLUDE_DETERMINISTIC",
    is_flag=True,
    help="With --reuse: also run the launches whose cause is the scene's data. Sends INCLUDE_DETERMINISTIC=1.",
)
@click.option(
    "--cpu-decode",
    "CPU_DECODE",
    is_flag=True,
    help="The built-in Alpamayo drivers decode the camera images on the CPU in every launch (AlpaSim's configs "
    "decode on the GPU): recommended with several rollouts per scene. Sends CPU_DECODE=1.",
)
@_RUN_TAG
@_WAIT
def library(env: Env, yes: bool, library: str, baseline: str | None, **_) -> int:
    """A scenario library's batch on Step Functions (pai-auto-alpasim-library, bin/pipeline_library.py), not on your
    computer: each launch a child execution of pai-auto-stage-alpasim on ec2, then the Report job on AWS Batch
    (scripts/alpasim_batch.py --collect) with the library's gates and, with --baseline, its gate_policy. The batch's
    folder (runs/stage=alpasim-batch/) gets the same files as `launch alpasim-batch`: gates.json, gate.json, the
    summaries and run.json. The plan is the batch's own plan and read-only checks (its evidence: line names the
    scenarios' profiles, with the track count of each NuRec scene's run.json), the deployed pins, the machine and
    the deployed code of its Report job. The start gives the pipeline its ID, the batch and each launch its run ID
    with their records, and writes the library's copy and launches.json into the batch's folder; the execution is
    alpasim-library-<pipeline ID>. --reuse alpasim-batch/<run-id> reruns only the launches of that batch that did not
    end OK: the reused ones keep their run IDs and start nothing. The Report job prints no value.

    A library with set: train (its split's train scenes only) is a training batch: no gates, no gate_policy and no
    verdict, never a --baseline or the evidence of an approval; mine its failures with `flywheel mine`.

    The execution fails when a launch failed or had no metrics; a NO-GO or INCONCLUSIVE verdict is in gates.json, not a
    failure. pipeline show prints the runs, `runs show alpasim-batch/<run-id>` the batch; pai ui shows the values."""
    if baseline == lib_flywheel.APPROVED:
        baseline = lib_flywheel.approved_baseline(Reader(aws.session(env)), lib_flywheel.SPEC.sha256_file(library))
        click.echo(
            f"baseline approved: {lib_flywheel.BATCH}/{baseline} (the newest PASS or GO batch of this library "
            "file that an approval names, on the deployed harness)",
            err=True,
        )
    return start(lib.library_request, library, baseline, kinds.given(), env=env, yes=yes)


@command(group, kind=RUN)
@click.argument("execution")
def summary(env: Env, yes: bool, execution: str) -> int:
    """One summary of an ended pai-auto-transfer execution (name or ARN): the plan prints the samples of its runs,
    --yes writes the end and each run's status into its pipeline record (catalog/pipelines/ of the data lake)."""
    return start(lib.summary_request, execution, env=env, yes=yes)


def _machines(r: Reader) -> dict[str, str]:
    """{contract key name: ARN} of the deployed state machines."""
    machines = {k.removesuffix(sfn.SUFFIX): arn for k, arn in r.state_machines().items()}
    if not machines:
        raise click.ClickException(
            f"no state machines in {r.aws.region}: set [stages.orchestration] enabled = true in pai.toml, then deploy "
            "PhysicalAiAutoOrchestration there"
        )
    return machines


@command(group, kind=READ, name="list")
@click.option(
    "--machine",
    help="Only this state machine: its contract key, e.g. transfer, improve-loop, alpasim-library, nurec-stage.",
)
@click.option(
    "--limit",
    type=click.IntRange(1, prefixes.EXEC_PAGE),
    default=5,
    show_default=True,
    help="Executions per state machine, newest first.",
)
@kinds.json_option
def list_(env: Env, machine: str | None, limit: int, as_json: bool) -> None:
    """The newest executions of every state machine of this deployment."""
    r = Reader(aws.session(env))
    machines = _machines(r)
    if machine and machine not in machines:
        raise click.ClickException(f"--machine: one of {', '.join(machines)}")
    rows = [
        {"machine": k, "state_machine": arn.rsplit(":", 1)[-1], "executions": r.executions(k + sfn.SUFFIX, limit)}
        for k, arn in machines.items()
        if not machine or k == machine
    ]
    if as_json:
        kinds.print_json(rows)
        return
    for row in rows:
        click.echo(f"== {row['state_machine']} ({row['machine']})")
        for x in row["executions"]:
            click.echo(f"  {x['name']}  {x['status']}  {x['started'] or '-'}  {x['stopped'] or '-'}")
        if not row["executions"]:
            click.echo("  (no executions)")


@command(group, kind=READ)
@click.argument("execution")
@kinds.json_option
def show(env: Env, execution: str, as_json: bool) -> None:
    """One execution (name or ARN): status, times, error and cause, the states it went through, and for a pipeline its
    pipeline ID and child runs (the run IDs of its input, or the ones that the runner Lambda derived). An improve loop
    with criteria: its verdict's states, N and counts (verdict.json, heldout.json), never a measured value; pai ui shows
    the values. The text holds no target; --json prints the execution input, whose criteria hold your targets."""
    r = Reader(aws.session(env))
    _machines(r)
    d = r.execution(r.find_execution(execution))
    kids = r.pipeline_children(d["machine"], d["arn"])
    if kids:
        d.update(pipeline_id=kids["pipeline_id"], children=kids["runs"])
        v = lib_flywheel.verdict_states(lib_flywheel.improve_verdict(r, kids["runs"]))
        if v:
            d["verdict"] = v
    d["machine"] = d["machine"].removesuffix(sfn.SUFFIX)
    if as_json:
        kinds.print_json(d, masked=True)
        return
    for k in ("name", "machine", "status", "started", "stopped", "error", "cause", "pipeline_id"):
        if d.get(k):
            click.echo(f"{k}: {mask.for_terminal(str(d[k]))}")
    for c in d.get("children", []):
        click.echo(
            f"  run  {c['step']}{'' if c['iteration'] is None else ' ' + str(c['iteration'])}  {c['dir']}/{c['run_id']}"
        )
    v = d.get("verdict")
    if v:
        got = [*lib_flywheel.VERDICT.lines(v["verdict"]), *lib_flywheel.VERDICT.lines(v["heldout"])]
        why = "verdict.json is not readable" if v["unreadable"] else "not yet (after the trained AlpaSim run)"
        click.echo(mask.for_terminal("\n".join(got or [f"verdict: {v['run']}: {why}"])))
        if got:
            click.echo(f"  the values: {hints.cmd('ui')} (the execution page)")
    for st in d["states"]:
        err = f"  {st['error']['error'] or st['error']['type']}" if st.get("error") else ""
        click.echo(mask.for_terminal(f"  {st['state']}  {st['entered'] or '-'}  {st['exited'] or '-'}{err}"))


COMMANDS = (group,)
