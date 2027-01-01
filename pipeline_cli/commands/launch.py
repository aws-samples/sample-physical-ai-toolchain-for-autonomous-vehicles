"""`launch`: a command per GPU stage of stacks/sfn_runner/stages.py (rows in lib/launch.py), plus caption, the preset
lists and AlpaSim batches."""

import os
import shlex
import sys
from collections.abc import Sequence

import click

from pipeline_cli.core import aws, hints, kinds, mask, prefixes, repo, runner
from pipeline_cli.core.env import Env
from pipeline_cli.core.errors import BadKey, NotDeployed, NotFound
from pipeline_cli.core.kinds import OFFLINE, RUN, command
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib import follow, recording
from pipeline_cli.lib import rollout_judge as lib_judge
from pipeline_cli.lib import launch as lib
from pipeline_cli.lib import runs as lib_runs
from pipeline_cli.lib.reader import Reader


def _started_run(seen: dict, env: Env, lake: bool):
    """The start echo's decision (R-CONF): None (withheld) until RUN_URI= names the run, then whether it is
    confidential."""
    ref = prefixes.started_ref(seen) if seen.get("run_uri") else None
    if not ref or "/" not in ref:
        return None
    d, run_id = ref.split("/", 1)
    return follow.confidential_run(Reader(aws.session(env)), lib_runs.run_where(d, lake=lake), d, run_id)


group = click.Group("launch", help="Start one GPU stage (the plan without --yes).")


def scene_notes(dataset_s3: str | None, env: Env, yes: bool) -> list[str]:
    """The plan's WARNING lines on the NCore sequence that NuRec trains on (none with --yes)."""
    if yes or recording.copy_checks_key(dataset_s3) is None:
        return []
    try:
        return recording.scene_warnings(Reader(aws.session(env)), dataset_s3)
    except Exception:  # noqa: BLE001  (a plan line only: the launcher's dry run checks the input itself)
        return []


def tracks_notes(given: dict, env: Env, yes: bool) -> list[str]:
    """The plan's tracks line of `launch nurec --autolabel-run`. Refuses, also with --yes, a run without run.json, a
    failed one, or one of another sequence."""
    ref = given.get("AUTOLABEL_RUN")
    if not ref:
        return []
    run_id = lib.run_refs({"AUTOLABEL_RUN": ref}, lib.run_ref_dirs("nurec"))["AUTOLABEL_RUN"]
    try:
        line = recording.autolabel_tracks(Reader(aws.session(env)), run_id, given.get("DATASET_S3"))
    except NotDeployed as e:
        line = f"autolabel/{run_id}: not read ({e})"
    except NotFound:
        raise lib.Refused(f"--autolabel-run autolabel/{run_id}: no run.json (a finished autolabel run?)") from None
    except BadKey:
        raise
    except Exception as e:  # noqa: BLE001  (a plan line only: the launcher and the runner check the run again)
        line = f"autolabel/{run_id}: not read ({type(e).__name__})"
    return [] if yes else [f"tracks     {line}"]


def path_notes(given: dict, env: Env, yes: bool) -> list[str]:
    """The plan's lines of `launch alpasim --nurec-run`: odometry jumps or turn-backs at the start, the driving time."""
    ref = given.get("NUREC_RUN")
    if yes or not ref:
        return []
    try:
        run_id = lib.run_refs({"NUREC_RUN": ref}, lib.run_ref_dirs("alpasim"))["NUREC_RUN"]
        off = given.get("START_OFFSET_US")
        return recording.nurec_path_warnings(
            Reader(aws.session(env)), run_id, int(off) if off else None, given.get("DRIVER"), given.get("RENDERER")
        )
    except Exception:  # noqa: BLE001  (a plan line only: the runner checks the scene itself)
        return []


def judge_notes(given: dict, env: Env, yes: bool) -> list[str]:
    """The plan's lines of `launch rollout-judge`: counts, names and states only."""
    if yes or not given.get("SOURCE_RUN"):
        return []
    try:
        return lib_judge.plan_lines(lib_judge.plan(Reader(aws.session(env)), given["SOURCE_RUN"], given))
    except BadKey:
        raise
    except Exception as e:  # noqa: BLE001  (a plan line only: the launcher's dry run checks the source itself)
        return [f"source     {given['SOURCE_RUN']}: not read ({type(e).__name__})"]


def outside_line(req: lib.Request) -> str | None:
    """The same command line with `--reservation none`, for a stage launch with a capacity reservation; else None."""
    fanout = req.argv == ("bin/transfer-fanout.sh",)
    if not fanout and req.argv[:2] != ("bin/pipeline-run.sh", "stage"):
        return None
    ctx = click.get_current_context(silent=True)
    args = ctx.meta.get(kinds.ARGS) if ctx else None
    if args is None or not lib.reservation_of(req.options, fanout):
        return None
    args = runner.regions_first(list(args), ctx)
    cut = args.index("--") if "--" in args else len(args)
    words, skip = [], False
    for w in args[:cut]:
        if skip or w.startswith("--reservation="):
            skip = False
        elif w == "--reservation":
            skip = True
        else:
            words.append(w)
    return " ".join([hints.prog(), shlex.join([*words, "--reservation", "none", *args[cut:]])])


def start(build, *args, env: Env, yes: bool, notes: Sequence[str] = ()) -> int:
    """Build a lib.launch request and run it. With --wait, follow the execution and exit with its code."""
    req = build(*args)
    run_env = env.lake() if req.lake else env
    if not yes or req.wait is None:
        code = runner.launch(list(req.argv), req.options, yes=yes, env=run_env, start=req.start, notes=notes)
        if not yes and code and (line := outside_line(req)):
            click.echo(
                f"without the reservation, if it refused the run (above): {line} (WARNING: an unused reservation "
                "still bills)",
                err=True,
            )
        return code
    options, seen = dict(req.options), {}
    wait = options.pop("WAIT", req.wait) == "1"
    # R-CONF: the echo holds no AlpaSim result line of a confidential run (flywheel-ops D9).
    echo = mask.Results(lambda: _started_run(seen, run_env, req.lake), follow.WITHHELD)
    code = runner.launch(
        list(req.argv),
        options,
        yes=True,
        env=run_env,
        start={**req.start, "WAIT": "0"},
        line=lambda text: prefixes.started(text, seen),
        show=echo.line,
    )
    ref = prefixes.started_ref(seen)
    if code or not wait or "arn" not in seen:
        if ref:
            click.echo("next: " + hints.cmd("runs watch", ref))
        return code
    f = follow.Follow.execution(Reader(aws.session(run_env)), seen["arn"], run_uri=seen.get("run_uri"))
    click.echo(f"following {f.x.name} (Ctrl-C stops following; the execution keeps running)")
    end = follow.until_end(f, click.echo)
    code = end.exit
    if f.map and code in (0, 1):  # a Transfer Map's summary.json, as bin/pipeline-run.sh's own wait wrote it
        s = lib.summary_request(f.map)
        code = runner.run(list(s.argv), s.options, run_env) or code
    click.echo(follow.line(f.label, end))
    return code


def _no_blank(_ctx, param, value):
    """FILES go space-joined to the launcher, so a path with a blank would become two."""
    if bad := next((v for v in value or () if any(c.isspace() for c in v)), None):
        raise click.BadParameter(
            f"{bad!r}: a path with a space or another blank (rename or move the file)", param=param
        )
    return value


def _option(row: lib.Row) -> click.Option:
    decl = f"{row.flag}/--no-{row.flag[2:]}" if row.kind == lib.ONOFF else row.flag
    kw = {
        lib.ONOFF: {"default": None},
        lib.FLAG: {"is_flag": True},
        lib.LIST: {"multiple": True},
        lib.CHOICE: {"type": click.Choice(row.choices)},
        lib.FILE: {"type": kinds.AbsPath(exists=True, dir_okay=False)},
        lib.FILES: {"type": kinds.AbsPath(exists=True, dir_okay=False), "multiple": True, "callback": _no_blank},
        lib.DIR: {"type": kinds.AbsPath(file_okay=False)},
    }.get(row.kind, {})
    return click.Option([decl, row.env], help=row.help, hidden=row.hidden, **kw)


# Licence terms of the default weights and data, shown in the stage's help
LICENCE = {
    "alpasim": "Licences: the default driver vavam's weights are research-only (VideoActionModel RAIL-M); the "
    "other Alpamayo drivers' weights are under OpenMDW-1.1; see NOTICE. --driver a2e_robotics_1cam: the Alpamayo 2 "
    "Edge for Robotics weights are under the NVIDIA OneWay Noncommercial License, for research or evaluation only. "
    "--renderer omnidreams: the OmniDreams "
    "weights are under the NVIDIA Open Model License, Built on NVIDIA Cosmos, and not for deployment in a vehicle; "
    "Cosmos Guardrail checks its prompts and frames, fail closed. --renderer sim-auto: the Cosmos 3 (Nano Sim-Auto) "
    "weights are under OpenMDW-1.1, Built on NVIDIA Cosmos; the same guardrail.",
    "alpagym": "Licence: AlpaGym trains Alpamayo (1.5): weights OpenMDW-1.1, code Apache-2.0; driver/ keeps "
    "LICENSE.OpenMDW-1.1 and NOTICE, keep them with the driver; check that your use fits the licence and the model "
    "card (THIRD_PARTY_LICENSES.md).",
    "alpamayo-export": "Licence: the export reads Alpamayo-R1-10B (weights OpenMDW-1.1, code Apache-2.0); onnx/ and "
    "engines/sm120/ keep LICENSE.OpenMDW-1.1 and NOTICE, keep them with the export; check that your use fits the "
    "licence and the model card (THIRD_PARTY_LICENSES.md).",
    "alpamayo-bench": "Licences: the benches run Alpamayo (1, 1.5, 2 Super and 2 Edge): weights OpenMDW-1.1, code "
    "Apache-2.0; the model/ of a 2edgesft run on --recipe data keeps LICENSE.OpenMDW-1.1 and NOTICE, keep them "
    "with the model; check that your use fits the licence and the model card (THIRD_PARTY_LICENSES.md).",
    "autolabel-train": "Licence: a default run trains on PhysicalAI-AV clips; this use must fit the NVIDIA "
    "Autonomous Vehicle Dataset License (internal development of AV or ADAS; clause 4.6 on derivative works); see "
    "NOTICE.",
    "rollout-judge": "Advisory: its outcomes never change a verdict, and a PASS of its agreement check is evidence "
    "only. Built on NVIDIA Cosmos (Cosmos-Reason2-8B, NVIDIA Open Model License).",
}


def launch_command(name: str, build) -> kinds.Command:
    """`launch <name>` from its rows; build(name, options) makes its request."""
    stages = repo.stages().STAGES
    spec = stages.get(name) or lib.EXTRA[name]
    rows = lib.rows_of(name)
    rules = lib.rules(name) if name in stages else []

    def callback(env: Env, yes: bool, **_) -> int:
        if name in stages and (note := lib.guard_note(name)):
            click.echo(note, err=True)  # the guard of this launch and its source
        given = kinds.given()
        if rate := lib.ncore_out_note(name, given):
            click.echo(rate, err=True)  # --ncore-out changes the frame rate
        if name == "nurec":
            notes = scene_notes(given.get("DATASET_S3"), env, yes) + tracks_notes(given, env, yes)
        elif name == "rollout-judge":
            notes = judge_notes(given, env, yes)
        else:
            notes = [] if yes else lib.renderer_notes(name, given) + lib.decode_note(name, given)
            notes += [] if yes else lib.logged_start_note(name, given)
            if name == "alpasim":
                notes += path_notes(given, env, yes)
            if name == "transfer" and not yes:
                notes += lib.preset_file_notes(given)
                notes += lib.clip_window_notes(given)
        return start(build, name, given, env=env, yes=yes, notes=notes)

    cmd = kinds.Command(
        name,
        kind=RUN,
        callback=callback,
        params=[_option(r) for r in rows],
        short_help=spec["step"],
        help=lib.flag_text(spec["about"], rows),
        epilog=" ".join(
            filter(
                None,
                [
                    LICENCE.get(name),
                    "The launcher's dry run checks, after its own defaults: " + "; ".join(rules) + "."
                    if rules
                    else None,
                ],
            )
        )
        or None,
    )
    flags = [o for p in cmd.params for o in (*p.opts, *p.secondary_opts)]
    assert len(flags) == len(set(flags)), f"launch {name}: two options share a flag"
    return cmd


for _stage in repo.stages().STAGES:
    group.add_command(launch_command(_stage, lib.stage_request))
group.add_command(launch_command("caption", lambda _name, options: lib.caption_request(options)))
group.add_command(launch_command("alpamayo-bench", lambda _name, options: lib.alpamayo_bench_request(options)))


@command(group, kind=OFFLINE, name="list")
@kinds.json_option
def list_(as_json: bool) -> None:
    """Every launch command with its step and backends (offline)."""
    rows = lib.catalogue()
    if as_json:
        kinds.print_json(rows)
        return
    width = max(len(r["command"]) for r in rows)
    for r in rows:
        click.echo(f"{r['command']:<{width}}  {r['step']:<28}  {', '.join(r['backends'])}")


@command(group, kind=OFFLINE)
@click.argument("which", type=click.Choice(tuple(lib.PRESET_LISTS)), required=False)
def presets(which: str | None) -> int:
    """The Transfer and Cosmos 3 presets, or one of the two lists (offline)."""
    names = [which] if which else list(lib.PRESET_LISTS)
    for name in names:
        if len(names) > 1:
            click.echo(f"== {name}")
        code = runner.run([sys.executable, "-I", *lib.PRESET_LISTS[name]])
        if code:
            return code
    return 0


@command(group, kind=RUN, name="alpasim-batch")
@click.argument("batch", type=kinds.AbsPath(exists=True, dir_okay=False))
@click.option("--parallel", type=click.IntRange(min=1), help="Launches at once (more than 1 sets FORCE=1 on each).")
@click.option("--continue-on-error", is_flag=True, help="Keep going after a failed run (sequential batches).")
@click.option("--no-upload", is_flag=True, help="Keep the summary local: no copy to s3://<artifacts-bucket>/runs/.")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Each launch's own dry run (DRY_RUN=1: reads and run-instances --dry-run). Starts nothing; takes no --yes.",
)
@click.option(
    "--report",
    type=kinds.AbsPath(exists=True, file_okay=False),
    help="Recompute the summaries and gates of a batch folder (local files only, but for the S3 reads of a "
    "--baseline run ID or of --baseline approved, read only). Takes no --yes.",
)
@click.option(
    "--baseline",
    metavar="RUN_ID|DIR|approved",
    help="A batch run ID or a local batch folder of the same library file, split seal and metric contract: "
    "the library's gate_policy against it (gate.json, gate.md). Refused before any launch when they "
    "differ. With --report too. approved: the newest PASS or GO batch of this library file that an "
    "approval of the Flywheel registry names as its evidence (pai flywheel registry show), run on the "
    "deployed harness (no candidate; its launches on the deployed scripts and pins).",
)
@click.option(
    "--no-canary",
    is_flag=True,
    help="With --parallel above 1, start every launch at once (by default the "
    "first runs alone and the others start after it succeeded with "
    "readable metrics).",
)
@click.option(
    "--reuse",
    metavar="RUN_ID",
    help="An alpasim-batch run of the same library file, split seal, metric "
    "contract and harness: a new batch run takes its launches that ended "
    "OK as they are (every rollout, none failed, the same request) and "
    "runs only the others. A launch whose cause is the scene's data "
    "(scene_invalid, map_or_route) will fail again: skipped. The plan "
    "reads that batch and its launches (read only).",
)
@click.option(
    "--include-deterministic", is_flag=True, help="With --reuse: also run the launches whose cause is the scene's data."
)
@click.option(
    "--alpagym-run",
    "ALPAGYM_RUN",
    help="AlpaGym weights for every launch of an ordinary batch (a library "
    "names them on a driver entry: alpagym_run). Sends ALPAGYM_RUN.",
)
@click.option(
    "--driver-ckpt-s3", "DRIVER_CKPT_S3", help="Built-in driver weights for every launch. Sends DRIVER_CKPT_S3."
)
@click.option(
    "--reasoning-overlay",
    "REASONING_OVERLAY",
    is_flag=True,
    help="The reasoning overlay on every launch. Sends REASONING_OVERLAY=1.",
)
@click.option(
    "--keep-steps",
    "KEEP_STEPS",
    is_flag=True,
    help="The steps of each rollout as the driver saw them (frames, ego poses, route, plans) to steps/ of every "
    "launch, for pai flywheel export policy. Sends KEEP_STEPS=1.",
)
@click.option(
    "--cpu-decode",
    "CPU_DECODE",
    is_flag=True,
    help="The built-in Alpamayo drivers decode the camera images on the CPU in every launch (AlpaSim's configs "
    "decode on the GPU): recommended with several rollouts per scene. Sends CPU_DECODE=1.",
)
def alpasim_batch(
    env: Env,
    yes: bool,
    batch: str,
    parallel: int | None,
    continue_on_error: bool,
    no_upload: bool,
    dry_run: bool,
    report: str | None,
    baseline: str | None,
    no_canary: bool,
    reuse: str | None,
    include_deterministic: bool,
    **_,
) -> int:
    """AlpaSim batch runs, scenes x drivers x repeats, one bin/run-gpu.sh alpasim each (scripts/alpasim_batch.py).
    The plan is the expanded runs (its --plan, no AWS; --baseline approved first reads the Flywheel registry, the
    deployed _build.json and the run.json of its evidence batches and their launches, read only).

    --reuse alpasim-batch/<run-id> reruns only the launches that did not end OK: the plan reads that batch, its
    launches and the deployed _build.json (read only), prints "k of n launches reused, m to run", and refuses another
    library file, split seal, metric contract or harness.

    Exit codes: 0 done (with --baseline: GO); 1 a launch failed, had no metrics or did not run; 2 a bad batch file, a
    refused baseline or reuse; 3 the library is not PASS, or NO-GO against the baseline; 6 INCONCLUSIVE against the
    baseline (a blocking metric with fewer than 10 pairs, or not evaluated)."""
    # --region is the script's own flag. --parallel keeps the script's default (R1). A baseline folder goes as an
    # absolute path: the script runs in the checkout.
    if baseline == lib_flywheel.APPROVED and not os.path.isdir(baseline):
        # Matched on the sha256 of the library file that runs (--report: that ran).
        ran = lib_flywheel.ran_copy(report) if report else batch
        baseline = lib_flywheel.approved_baseline(Reader(aws.session(env)), lib_flywheel.SPEC.sha256_file(ran))
        click.echo(
            f"baseline approved: {lib_flywheel.BATCH}/{baseline} (the newest PASS or GO batch of this library "
            "file that an approval names, on the deployed harness)",
            err=True,
        )
    base = os.path.abspath(baseline) if baseline and os.path.isdir(baseline) else baseline
    reuse = lib.run_refs({"REUSE": reuse}, {"REUSE": "alpasim-batch"})["REUSE"] if reuse else None
    argv = [
        sys.executable,
        "-I",
        "scripts/alpasim_batch.py",
        batch,
        "--region",
        env.region,
        *(["--parallel", str(parallel)] if parallel else []),
        *(["--continue-on-error"] if continue_on_error else []),
        *(["--no-upload"] if no_upload else []),
        *(["--baseline", base] if base else []),
        *(["--no-canary"] if no_canary else []),
        *(["--reuse", reuse] if reuse else []),
        *(["--include-deterministic"] if include_deterministic else []),
    ]
    if dry_run or report:
        if yes:
            raise click.ClickException("--dry-run and --report start nothing: drop --yes")
        return runner.run(
            [*argv, *(["--report", report] if report else []), *(["--dry-run"] if dry_run else [])], kinds.given(), env
        )
    return runner.launch(argv, kinds.given(), yes=yes, env=env, dry={}, dry_args=["--plan"])


COMMANDS = (group,)
