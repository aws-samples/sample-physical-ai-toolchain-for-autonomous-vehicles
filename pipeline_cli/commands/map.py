"""`map`: offline checks and georeferencing of AlpaSim scene maps.

A scene derived from PhysicalAI-AV is confidential: check it on the desktop from /mnt/runs, not a copy.
"""

import sys

import click

from pipeline_cli.core import runner
from pipeline_cli.core.kinds import OFFLINE, AbsPath, command

group = click.Group("map", help="Check and georeference AlpaSim scene maps (offline).")
FILE = AbsPath(exists=True, dir_okay=False)
usdz_option = click.option("--scene-usdz", "usdz", type=FILE, required=True, help="Your scene (a local NuRec .usdz).")
start_option = click.option(
    "--start-offset-us",
    "start_us",
    type=int,
    help="Rollout start after the first rig pose in µs (the run's START_OFFSET_US).",
)


def _check(usdz: str, xodr: str, start_us: int | None) -> int:
    start = ["--start-us", str(start_us)] if start_us is not None else []
    return runner.run([sys.executable, "-I", "scripts/map_check.py", usdz, xodr, *start])


@command(group, kind=OFFLINE)
@usdz_option
@click.option("--scene-map", "xodr", type=FILE, required=True, help="The map to check (a local OpenDRIVE .xodr).")
@start_option
def check(usdz, xodr, start_us):
    """Check a map against the scene's recorded poses.

    The check a run with SCENE_MAP makes before its GPU work: AlpaSim's route rule. Exits 0 on PASS, 1 on FAIL,
    2 on bad input."""
    return _check(usdz, xodr, start_us)


@command(group, kind=OFFLINE)
@usdz_option
@click.option(
    "--supplier-map",
    "supplier",
    type=FILE,
    required=True,
    help="The supplier's OpenDRIVE map (tmerc / UTM, with a PROJ <geoReference>).",
)
@click.option("--scene-map", "out", type=AbsPath(dir_okay=False), required=True, help="The scene-frame map to write.")
@start_option
def georef(usdz, supplier, out, start_us):
    """Move a supplier's map into the scene's frame, then check it.

    The scene's T_world_base (rig_trajectories.json) gives the move. Stops at the first failure. The supplier's
    licence decides where the moved map may be kept."""
    code = runner.run([sys.executable, "-I", "scripts/map_georef.py", usdz, supplier, out])
    return code or _check(usdz, out, start_us)


@command(group, name="from-path", kind=OFFLINE)
@usdz_option
@click.option("--scene-map", "out", type=AbsPath(dir_okay=False), required=True, help="The map to write (.xodr).")
@click.option(
    "--width",
    type=click.FloatRange(2.0, 12.0),
    default=4.0,
    show_default=True,
    help="The lane width in m.",
)
@start_option
def from_path(usdz, out, width, start_us):
    """Write a one-lane map along the scene's recorded path, then check it.

    For a drive without a map (an off-road recording): the MAP route follows the path the car drove, and
    --renderer omnidreams draws road edges along it. A stand-in, not a survey. Exits 0 on PASS, 1 on FAIL,
    2 on bad input."""
    start = ["--start-us", str(start_us)] if start_us is not None else []
    return runner.run([sys.executable, "-I", "scripts/map_from_path.py", usdz, out, "--width", str(width), *start])


COMMANDS = (group,)
