"""`desktop`: the GPU developer desktop (bin/desktop.sh, bin/desktop_app.py). No public IP: SSM only.

terminate's plan is a run without CONFIRM (its own dry run). connect and password hand out a secret, so the agent
guard denies them.
"""

import sys

import click

from pipeline_cli.core import aws, hints, kinds, mask, runner
from pipeline_cli.core.kinds import READ, RUN, SECRET, command
from pipeline_cli.lib import desktop, follow
from pipeline_cli.lib.reader import Reader


def _app_log():
    """show= of a desktop app's log: AlpaSim's result lines are always withheld, as the log belongs to no run
    (flywheel-ops D9)."""
    return mask.Results(True, follow.DESKTOP_WITHHELD, inside=True).line


CONFIRM = {"CONFIRM": "1"}

group = click.Group(
    "desktop", help="Launch, connect to, stop and image the GPU developer desktop (SSM only, no public IP)."
)


@command(group, kind=RUN)
@click.option(
    "--persist/--no-persist",
    "PERSIST",
    default=None,
    envvar="DESKTOP_PERSIST",
    help="Stop instead of terminate (On-Demand); the next launch starts the stopped desktop and applies only "
    "--idle-minutes, --idle-stop / --no-idle-stop and --hours to it (PERSIST=1 / 0; default: DESKTOP_PERSIST, "
    "else 0).",
)
@click.option(
    "--idle-minutes",
    "IDLE_MINUTES",
    type=int,
    metavar="N",
    help="Stop after N minutes without a DCV connection while not busy (IDLE_MINUTES).",
)
@click.option(
    "--idle-stop/--no-idle-stop",
    "IDLE_STOP",
    default=None,
    help="--no-idle-stop keeps the desktop running without a DCV connection until its hard limit "
    "(IDLE_STOP=0; the hard limit always stays) [default: idle stop on].",
)
@click.option(
    "--hours",
    "DESKTOP_HOURS",
    type=click.IntRange(1, 168),
    metavar="N",
    help="Hard limit in hours, 1-168, counted from the start (DESKTOP_HOURS) [default: 8]; it is never off.",
)
@click.option(
    "--dcv-session",
    "DCV_SESSION",
    type=click.Choice(["console", "virtual"]),
    help="The DCV session: the GPU's own display or a virtual one (DCV_SESSION).",
)
@click.option("--dcv-max-res", "DCV_MAX_RES", metavar="WxH", help="Largest DCV resolution (DCV_MAX_RES).")
@click.option("--dcv-gl", "DCV_GL", is_flag=True, help="OpenGL in a virtual session (DCV_GL=1).")
@click.option("--jp-input", "DESKTOP_JP_INPUT", is_flag=True, help="Japanese input (DESKTOP_JP_INPUT=1).")
@click.option(
    "--keep-on-fail",
    "KEEP_ON_FAIL",
    is_flag=True,
    help="Keep a desktop whose setup failed, for debugging (KEEP_ON_FAIL=1).",
)
@click.option(
    "--repo-bundle/--no-repo-bundle",
    "REPO_BUNDLE",
    default=None,
    help="Give the desktop a copy of this checkout's HEAD (REPO_BUNDLE=1 / 0).",
)
@click.option(
    "--dcv-auth",
    "DCV_AUTH",
    type=click.Choice(["token", "none"]),
    help="A per-launch DCV token, or no DCV login: the SSM forward is then the only gate (DCV_AUTH).",
)
@click.option(
    "--dcv-token-ttl-min",
    "DCV_TOKEN_TTL_MIN",
    type=int,
    metavar="N",
    help="Replace the DCV token N minutes after its first use; 0: at the next launch (DCV_TOKEN_TTL_MIN).",
)
@click.option(
    "--types",
    "TYPES",
    multiple=True,
    metavar="TYPE",
    help="Instance types to try, in order; repeatable (TYPES, space-joined).",
)
@click.option(
    "--use-ami/--no-use-ami",
    "USE_AMI",
    default=None,
    help="Start from the AMI of `desktop image`, or from the plain DLAMI (USE_AMI=1 / 0).",
)
@click.option("--dcv-idle-timeout", "DCV_IDLE_TIMEOUT", type=int, hidden=True)
@click.option("--dcv-version", "DCV_VERSION", hidden=True)
@click.option("--dcv-sha256", "DCV_SHA256", hidden=True)
@click.option("--setup-wait-min", "SETUP_WAIT_MIN", type=int, hidden=True)
@click.option("--run-tag", "RUN_TAG", hidden=True)
def launch(env, yes: bool, **_) -> int:
    """Launch the desktop (Spot, then On-Demand) and wait until its setup is done. On a running desktop,
    --idle-minutes, --no-idle-stop / --idle-stop and --hours change its limits over SSM Run Command (the plan says
    what it would apply); the hard limit always stays."""
    return runner.launch(["bin/desktop.sh", "launch"], kinds.given(), yes=yes, env=env)


@command(group, kind=SECRET)
@click.option(
    "--open/--no-open",
    "OPEN",
    default=None,
    help="Open the URL in the browser once the forward is up, or only print it (OPEN=1 / 0).",
)
@click.option("--local-port", "LOCAL_PORT", type=int, metavar="N", help="Local end of the forward (LOCAL_PORT).")
def connect(env, **_) -> None:
    """SSM port forward to the desktop's DCV; prints and opens the URL with this launch's DCV token (a secret)."""
    runner.exec_(["bin/desktop.sh", "connect"], kinds.given(), env)


@command(group, kind=SECRET)
@click.option("--show", "SHOW", is_flag=True, help="Print the password instead of copying it (SHOW=1).")
@click.option("--cvat", "CVAT", is_flag=True, help="The desktop CVAT's pai-admin password instead (CVAT=1).")
def password(env, **_) -> int:
    """Copy this launch's ubuntu password (sudo, polkit and app prompts on the desktop) to the clipboard."""
    return runner.run(["bin/desktop.sh", "password"], kinds.given(), env)


@command(group, kind=READ)
def status(env) -> int:
    """Running and stopped persistent desktops, their setup progress and the size of each kept disk, which bills."""
    return runner.run(["bin/desktop.sh", "status"], {}, env)


@command(group, kind=RUN)
@click.option(
    "--no-wait",
    "NO_WAIT",
    is_flag=True,
    help="Return at once; the workspace is saved while the desktop shuts down (NO_WAIT=1).",
)
def stop(env, yes: bool, **_) -> int:
    """Stop the running desktop: a persistent one stops and keeps its disk, any other terminates."""
    return runner.launch(["bin/desktop.sh", "stop"], kinds.given(), yes=yes, env=env)


@command(group, kind=RUN)
@click.option("--iid", "IID", metavar="ID", help="Only this desktop, persistent or not (IID).")
def terminate(env, yes: bool, **_) -> int:
    """Delete the persistent desktop(s) with their disks; the plan lists them and their disks, which bill while kept."""
    return runner.launch(["bin/desktop.sh", "terminate"], kinds.given(), yes=yes, env=env, dry={}, start=CONFIRM)


@command(group, kind=READ)
@click.option(
    "--iid",
    "IID",
    metavar="ID",
    help="The desktop whose saved workspace to fetch (IID) [default: the last one launched from here].",
)
@click.option(
    "--dest",
    "DEST",
    type=kinds.AbsPath(file_okay=False),
    metavar="DIR",
    help="Where to put it (DEST) [default: desktop-workspace/<id> in the checkout].",
)
def pull(env, **_) -> int:
    """Fetch the workspace the desktop saved when it stopped: repository bundle, uncommitted diff, untracked files."""
    return runner.run(["bin/desktop.sh", "pull"], kinds.given(), env)


def _after_dashes() -> tuple[str, ...]:
    """The words after the first -- of the command line."""
    args = click.get_current_context().meta.get(kinds.ARGS) or []
    return tuple(args[args.index("--") + 1 :]) if "--" in args else ()


@command(group, kind=READ)
@click.option(
    "--write-config", is_flag=True, help="Write ~/.ssh/pai-desktop.conf (ssh pai-desktop, VS Code Remote-SSH) and exit."
)
@click.option("--ssh-key", "SSH_KEY", type=kinds.AbsPath(dir_okay=False), hidden=True)
@click.option("--ssh-conf", "SSH_CONF", type=kinds.AbsPath(dir_okay=False), hidden=True)
@click.argument("remote", nargs=-1, type=click.UNPROCESSED, metavar="[-- CMD...]")
def ssh(env, write_config: bool, remote: tuple[str, ...], **_) -> int:
    """SSH into the running desktop over SSM (EC2 Instance Connect key, no inbound port); -- CMD... runs one command
    there instead of a shell."""
    if write_config:
        if remote:
            raise click.ClickException("--write-config takes no remote command")
        return runner.run(["bin/desktop.sh", "ssh-config"], kinds.given(), env)
    # The agent guard judges only the words after --: others would pass for this command's own.
    if remote and remote != _after_dashes():
        example = hints.cmd("desktop ssh", "--", "nvidia-smi")
        raise click.ClickException(f"the remote command goes after --, e.g. {example}")
    runner.exec_(desktop.ssh_argv(remote), kinds.given(), env)


@command(group, kind=RUN)
@click.option("--keep", "KEEP", type=int, metavar="N", help="Desktop AMIs to keep, newest first (KEEP).")
def image(env, yes: bool, **_) -> int:
    """Snapshot the running desktop into the AMI later launches start from. It first deletes weights, scenes, tokens
    and personal state from the desktop's disk: the plan lists them for a persistent desktop."""
    return runner.launch(["bin/desktop.sh", "image"], kinds.given(), yes=yes, env=env, start=CONFIRM)


@command(group, kind=RUN)
def refresh(env, yes: bool) -> int:
    """Copy the deployed s3://<artifacts-bucket>/code/scripts/ onto the running desktop's tools (/opt/desktop, /usr/local/bin,
    /usr/local/lib/pai and /opt's scripts), as root over SSM Run Command: a desktop keeps the copies of its first
    launch, also after a stop and start. The plan reads only: it lists the files that differ, from the deployed files
    read here and the sha256 of the desktop's copies read as ubuntu over SSH."""
    return runner.launch(["bin/desktop.sh", "refresh"], {}, yes=yes, env=env)


@command(group, kind=RUN, name="app")
@click.argument("app", type=click.Choice(sorted(desktop.APPS)))
@click.option(
    "--file",
    "FILE",
    metavar="PATH",
    help="ncore: the NCore v4 component group on the desktop, /mnt/runs/…/pai_<clip>.json (FILE).",
)
@click.option("--port", "PORT", type=int, metavar="N", help="Local port of the proxy (PORT) [default: the app's port].")
@click.option("--open/--no-open", "OPEN", default=None, help="Open the browser, or only print APP_URL= (OPEN=1 / 0).")
@click.option("--app-wait-s", "APP_WAIT_S", type=int, hidden=True)
def app_(env, yes: bool, app: str, **_) -> int:
    """Open the desktop's FiftyOne, ncore_vis or Cosmos Dataset Search (cds: its Swagger page, after pai-install cds
    in the DCV session) in this computer's browser through SSM and a guarded proxy on 127.0.0.1; Ctrl-C closes it.
    The data it shows is confidential: keep it on this screen."""
    # -I keeps the user's site and the working directory off sys.path
    return runner.launch([sys.executable, "-I", "bin/desktop_app.py"], kinds.given() | {"APP": app}, yes=yes, env=env)


@command(group, kind=RUN, name="open")
@click.argument("app", type=click.Choice(desktop.GUI_APPS))
@click.argument("words", nargs=-1, type=click.UNPROCESSED, metavar="[ARG] [-- OVERRIDES...]")
@click.option(
    "--nurec-run",
    metavar="RUN_ID",
    help="alpasim-drive, nurec-view: the launch nurec run whose scene opens (its last.usdz, or the "
    "scene of --experiment).",
)
@click.option(
    "--experiment",
    metavar="NAME",
    help="The run's scene under experiments/NAME/ or output/NAME/, for example a copy with a ground that "
    "you prepared (the plan lists them).",
)
@click.option("--scene", metavar="clipgt-…", help="alpasim-drive: an NVIDIA scene instead of a scene of your own.")
@click.option(
    "--map",
    "map_ref",
    metavar="NAME|SHA256|S3_URI",
    help="alpasim-drive: the OpenDRIVE map of the --nurec-run scene (SCENE_MAP): an .xodr under the "
    "artifacts bucket's datasets/ by its folder or file name, its path under datasets/ or its sha256, or an "
    "s3:// URI (also the map.xodr of a dataset import under maps/) [default: the map of the newest AlpaSim "
    "run on this scene, if any].",
)
@click.option(
    "--start-offset-us",
    type=click.IntRange(0, 9_999_999_999),
    metavar="US",
    help="alpasim-drive: start the rollout US µs after the scene's first rig pose (START_OFFSET_US) "
    "[default: the newest AlpaSim run on this scene's].",
)
@click.option(
    "--ego-box",
    metavar="L,W,H,X",
    help="alpasim-drive: the vehicle's box in metres (length, width, height, and its centroid x minus half "
    "the length) for a scene without rig_bbox; it becomes the vehicle override [default: the newest "
    "AlpaSim run on this scene's override].",
)
@click.option(
    "--follow/--no-follow",
    default=True,
    help="With --yes: follow the app's log (and alpasim-drive's driver.log) until it exits; Ctrl-C stops "
    "following, the app keeps running [default: follow].",
)
def open_(
    env,
    yes: bool,
    app: str,
    words: tuple[str, ...],
    nurec_run,
    experiment,
    scene,
    map_ref,
    start_offset_us,
    ego_box,
    follow: bool,
) -> int:
    """Open a GUI app on the desktop's screen (its DCV session) from this computer over SSH: AlpaSim driving, the NuRec
    viewer, world-model driving (sim-auto-drive: Cosmos 3 (Nano Sim-Auto) in FlashDreams, a g7e desktop), Lichtblick,
    rerun, FiftyOne, or a page of the desktop in Firefox (browser http://localhost:PORT/…). The plan resolves the
    scene, the map, the start and the ego box and runs pai-gui check there; ARG is fiftyone's dataset, browser's page
    or sim-auto-drive's scene (residential, rain, snow), view count (1, 4, 7) and no-ui, and the words after -- are
    alpasim-drive's wizard overrides. The start goes as a script on
    SSH's stdin, the app detaches on the desktop, and its log follows here. Watch and click it in the DCV tab."""
    overrides = list(_after_dashes())
    extra = list(words[: len(words) - len(overrides)])
    gui, notes = desktop.gui_words(
        lambda: Reader(aws.session(env)),
        app,
        extra=extra,
        overrides=overrides,
        nurec_run=nurec_run,
        experiment=experiment,
        scene=scene,
        map_ref=map_ref,
        start_us=start_offset_us,
        ego_box=ego_box,
    )
    for line in notes:
        click.echo(mask.for_terminal(line), err=True)
    code = runner.launch(
        desktop.OPEN_ARGV, desktop.open_env(app, gui, follow=follow), yes=yes, env=env, show=_app_log()
    )
    if not yes and code == 127:  # no pai-gui on the desktop
        click.echo(
            "the desktop's tools differ from this checkout (no pai-gui): deploy PhysicalAiAutoBase, then "
            f"{hints.cmd('desktop refresh')}",
            err=True,
        )
    elif not yes and code == 0:
        click.echo(f"or in a terminal on the desktop: {desktop.gui_line(app, gui)}", err=True)
    elif yes and follow and code == runner.INTERRUPTED:
        click.echo(
            f"stopped following: {app} keeps running on the desktop (close its window there to end it). "
            f"Follow it again: {hints.cmd('desktop logs', app=app, follow=True)}",
            err=True,
        )
    return code


@command(group, kind=READ)
@click.option("--app", type=click.Choice(desktop.GUI_APPS), help="Its newest launch [default: the newest of any app].")
@click.option("--follow", is_flag=True, help="Follow it until the app exits; Ctrl-C stops following, the app runs on.")
def logs(env, app: str | None, follow: bool) -> int:
    """The log of the newest GUI app `desktop open` (or pai-gui) started on the desktop, and alpasim-drive's
    driver.log, over SSH (as desktop ssh: no ssh config needed); text only, escape characters stripped and secrets
    masked, and AlpaSim's result lines withheld (the log belongs to no run; its results stay on the desktop). Starts
    nothing."""
    code = runner.run(desktop.LOGS_ARGV, desktop.logs_env(app, follow=follow), env, show=_app_log())
    if follow and code == runner.INTERRUPTED:
        click.echo(f"stopped following: {app or 'the app'} keeps running on the desktop", err=True)
    return code


COMMANDS = (group,)
