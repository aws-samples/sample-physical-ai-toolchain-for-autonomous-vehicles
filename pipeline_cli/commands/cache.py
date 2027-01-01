"""`cache`: the cache fill and its status. The GPU side (PhysicalAiAutoCacheFill) fills the models and the AlpaSim,
Curator and NuRec images; the data-lake side (PhysicalAiAutoLakeCacheFill) the caption guardrail's word lists and
the caption image (docs/design/cache-fill.md D8)."""

import click

from pipeline_cli.core import aws, kinds, mask, runner
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib import cache as lib
from pipeline_cli.lib.reader import Reader

group = click.Group("cache", help="Fill the model and image cache and read its status.")
SIDE_NAMES = {"gpu": "GPU side", "lake": "data-lake side"}


@command(group, kind=RUN)
@click.option(
    "--models",
    "MODELS",
    metavar="KEYS",
    help="default, all or model keys a,b of either list (pins/cache.json); a key selects its side [default: default].",
)
@click.option(
    "--fill",
    "FILL",
    type=click.Choice(lib.FILLS),
    help="What to fill on each selected side. all: the models and the images; with --models default or all, the GPU "
    "side also builds the Curator, NuRec and scenario images, each in a build of its own. curator, nurec (the NuRec "
    "images, built from NuRec's source) or scenario (the scenario preview image, [stages.scenario] enabled = true): "
    "that build only, GPU only [default: all].",
)
@click.option("--force", "FORCE", is_flag=True, help="Fill again what is already there (sends FORCE=1).")
@click.option(
    "--dcgm-exporter",
    "ALPASIM_DCGM_EXPORTER",
    is_flag=True,
    hidden=True,
    help="Build alpasim-base with NVIDIA DCGM (sends ALPASIM_DCGM_EXPORTER=1).",
)
def fill(env, yes, **_):
    """Fill the shared model and image cache of each deployed side.

    bin/cache-fill.sh run: one CodeBuild build (billed build time) for each side. A whole fill (--fill all, --models
    default or all) adds a Curator, a NuRec and a scenario build on the GPU side, each only when ECR lacks its images
    and has its repository. The
    GPU side downloads from Hugging Face and writes to cache/ and ECR in the GPU region; the data-lake side writes the
    word lists to the data lake and the caption image to ECR in the data-lake region (--src-region)."""
    return runner.launch(["bin/cache-fill.sh", "run"], kinds.given(), yes=yes, env=env)


def _echo_build(build: dict) -> None:
    for k, v in build.items():
        click.echo(mask.for_terminal(f"  {k:<6}  {'-' if v is None else v}"))


@command(group, kind=READ)
@click.option(
    "--build",
    "build_id",
    metavar="ID",
    help="This build (a started: line of cache fill; its side from its project) [default: the latest of each side].",
)
@kinds.json_option
def status(env, build_id, as_json):
    """Show the latest cache-fill build of each side, or --build.

    --json gives {"gpu": …, "lake": …}: a build, null (no build yet) or, for a side that is not deployed, its stack,
    region, setting and deploy; with --build only the key of its side."""
    reader = Reader(aws.session(env))
    got = {reader.build_side(build_id): reader.build(build_id)} if build_id else reader.fill_status()
    if as_json:
        kinds.print_json(got)
        return 0
    for side, b in got.items():
        spec = lib.SIDES[side]
        if b is not None and b.get("deployed") is False:
            hint = f"; {b['hint']}" if b.get("hint") else ""
            click.echo(
                mask.for_terminal(
                    f"{SIDE_NAMES[side]}: {b['stack']} is not deployed in {b['region']}. It needs {b['setting']}; "
                    f"deploy it with `{b['deploy']}`{hint}"
                )
            )
            continue
        click.echo(f"{SIDE_NAMES[side]} ({spec['stack']}, {reader.aws.region_of(spec['where'])}):")
        if b is None:
            click.echo("  no builds yet")
        else:
            _echo_build(b)
    return 1 if all(b is not None and b.get("deployed") is False for b in got.values()) else 0


COMMANDS = (group,)
