"""`labels`: a sequence out to an external labelling tool as a vendor-neutral package, its labels back as a label
set (docs/design/external-labelling.md)."""

import sys
from pathlib import Path

import click

from pipeline_cli.core import aws, hints, kinds, repo, runner
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib import labelling
from pipeline_cli.lib.reader import Reader

group = click.Group(
    "labels",
    help="Label sequences in an external tool: export a labelling package, download it, import the labels.\n\n"
    "All three work on the artifacts bucket of --region.",
)
NCORE_LAUNCHER = [sys.executable, "-I", "bin/data_ncore.py"]
IMPORT_LAUNCHER = [sys.executable, "-I", "bin/labels_import.py"]
_SEQUENCE_S3 = click.option(
    "--sequence-s3",
    "SEQUENCE_S3",
    required=True,
    metavar="S3_URI",
    help="An NCore sequence folder of the artifacts bucket of --region: "
    "s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive>/run_id=<run>/sequence/ (data ncore-export or a "
    "dataset import) or s3://<artifacts-bucket>/datasets/<folder>/ (a sequence of your own).",
)
_NAME = click.option("--name", "NAME", required=True, help="The package's name: 1-64 letters, digits, _ and -.")


@command(group, kind=RUN)
@_SEQUENCE_S3
@_NAME
@click.option(
    "--frames",
    "FRAMES",
    type=click.IntRange(1, labelling.PK.FRAMES_MAX),
    help=f"The lidar frames, spread evenly over the sequence [default: {labelling.PK.FRAMES_DEFAULT}].",
)
@click.option(
    "--no-cameras",
    "NO_CAMERAS",
    flag_value="1",
    help="The lidar frames only. Without it the camera frames go too, and only when the sequence's checks.json "
    "says that they are anonymised.",
)
def export(env, yes: bool, **_options) -> int:
    """Make a labelling package of one NCore sequence (a billed Fargate job of the samples job; prints RUN_ID).

    The package (pai-auto/labelling-package/v1) holds --frames lidar frames as binary PCD in the rig frame, the
    nearest frame of each pinhole camera, their calibration and the rig poses. It holds no drive ID, sequence ID,
    absolute time or geographic coordinates: times count from the first frame and positions from its rig position.
    batch.json beside it keeps those for labels import, and never goes to the tool. A PhysicalAI-AV sequence is
    refused, and so are camera frames that are not anonymised. The job writes ncore/…/labelling/<NAME>/ beside the
    sequence (for a folder of datasets/: ncore/datasets/<folder>/labelling/<NAME>/), batch.json last. The plan is the
    launcher's DRY_RUN=1: the sequence's checks, its stores, lidars and cameras, and whether a package of NAME is
    there."""
    options = {**kinds.given(), "FORMAT": "labelling", "ALLOW_UNREDACTED": "1"}
    return runner.launch([*NCORE_LAUNCHER, "samples"], options, yes=yes, env=env)


@command(group, kind=READ)
@_SEQUENCE_S3
@_NAME
@click.option(
    "--to",
    "to",
    type=kinds.AbsPath(file_okay=False),
    help="A new or empty folder [default: build/labelling/<NAME>/ in the checkout].",
)
def download(env, to: str | None, **options) -> int:
    """Copy a package that labels export made to a local folder: package/ (what the labelling tool gets) and
    batch.json (keep it private: labels import reads it).

    It needs batch.json, which the export writes last, and checks each file against the sha256 of package.json. It
    never overwrites a folder that holds files, and it refuses a PhysicalAI-AV sequence."""
    # In the checkout: pai data erase names build/labelling/ there as a manual step.
    dest = Path(to) if to else repo.ROOT / "build" / "labelling" / options["NAME"]
    got = labelling.download(Reader(aws.session(env)), options["SEQUENCE_S3"], options["NAME"], dest)
    click.echo(
        f"downloaded package {got['package']}: {got['samples']} sample(s), {got['frames']} frames, cameras "
        f"{', '.join(got['cameras']) or 'none'}, {got['files']} files, {got['bytes'] / 1e6:.1f} MB to {got['dir']}"
    )
    click.echo(f"the tool gets {Path(got['dir']) / labelling.PK.PACKAGE_DIR}/ only; batch.json stays here")
    click.echo(
        "next: upload the package with the tool's adapter (scripts/partner/), label it, export the labels as a "
        "label-exchange file, then "
        + hints.cmd("labels import", "EXCHANGE", package=got["dir"], set="SET", split="train")
    )
    return 0


@command(group, kind=RUN, name="import")
@click.argument("exchange", metavar="EXCHANGE", type=kinds.AbsPath(exists=True, dir_okay=False))
@click.option(
    "--package",
    "PACKAGE",
    required=True,
    type=kinds.AbsPath(exists=True, file_okay=False),
    help="The folder of labels download (package/ and batch.json).",
)
@click.option("--set", "SET", required=True, help="The label set: datasets/labels/<SET>/ of the artifacts bucket.")
@click.option(
    "--split",
    "SPLIT",
    required=True,
    type=click.Choice(["train", "eval"]),
    help="The split of this sequence in the set (training needs both).",
)
@click.option(
    "--accept",
    "ACCEPT",
    type=click.Choice(sorted(labelling.PK.ACCEPT)),
    help="The sample statuses that count: reviewed, or labelled and reviewed [default: reviewed].",
)
@click.option(
    "--min-points",
    "MIN_POINTS",
    type=click.IntRange(0, 1000),
    help="Leave out a box with fewer lidar points of its frame [default: 5; 0 keeps every box].",
)
def import_(exchange: str, env, yes: bool, **_options) -> int:
    """Import the labels of EXCHANGE (a pai-auto/label-exchange/v1 file of a tool's adapter) as a label set
    (pai-auto/reviewed-labels/v1) in datasets/labels/<SET>/ (operator credentials: no role writes datasets/).

    Each box goes from the package's world frame into the rig frame of its lidar frame. A box of a class that is not
    one of the package's classes stops the import. Every frame of an accepted sample counts as reviewed. A sequence
    under ncore/ is copied to datasets/ncore/<sequence_id>/<run>/ (training reads only datasets/). The set keeps
    the other sequences of a labels.json that is there; labels.json goes last. The plan is the launcher's DRY_RUN=1:
    the same checks, the boxes kept and left out, and each copy and write it would make."""
    return runner.launch(IMPORT_LAUNCHER, {**kinds.given(), "EXCHANGE": exchange}, yes=yes, env=env)


COMMANDS = (group,)
