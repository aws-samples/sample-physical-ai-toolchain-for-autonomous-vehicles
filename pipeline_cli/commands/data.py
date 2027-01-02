"""`data`: uploads into the data lake, the catalogue, clip sync, NCore conversion, anonymisation and the bench sample
sets."""

import sys

import click

from pipeline_cli.core import aws, hints, kinds, mask, prefixes, runner
from pipeline_cli.core.errors import Forbidden
from pipeline_cli.core.kinds import OFFLINE, READ, RUN, command
from pipeline_cli.lib import (
    catalog as catalog_lib,
    coverage as coverage_lib,
    erasure,
    ingest,
    piireport,
    promote,
    readiness as readiness_lib,
    recording,
)
from pipeline_cli.lib import sources as lib_sources
from pipeline_cli.lib.reader import Reader

group = click.Group(
    "data",
    help="Upload recordings and videos, sync clips, convert to NCore and anonymise.\n\n"
    "upload, status, sources, coverage, catalog, ncore and anonymise-upload run in the data-lake "
    "region (--src-region); sync-clips, ncore-export, sync-ncore, promote-export, "
    "samples, sync-samples and upload-samples write into the artifacts bucket "
    "(--region).",
)
# Both map to TRANSFER_RUN: bin/recording.sh looks for the run in both folders.
SYNC_NCORE = {"transfer": "TRANSFER_RUN", "cosmos3": "TRANSFER_RUN"}
NCORE_LAUNCHER = [sys.executable, "-I", "bin/data_ncore.py"]
ERASE_LAUNCHER = [sys.executable, "-I", "bin/data_erase.py"]
RESTORE_LAUNCHER = [sys.executable, "-I", "bin/data_restore.py"]
UPLOAD_SAMPLES_LAUNCHER = [sys.executable, "-I", "bin/upload_samples.py"]
catalog = click.Group(
    "catalog",
    help="The catalogue's sources, licences, vehicles, rig revisions, calibrations and "
    "mounts (catalog/ of the data lake): import a file of them, list them.",
)
group.add_command(catalog)


@command(catalog, kind=RUN, name="import")
@click.argument("file", metavar="FILE", type=kinds.AbsPath(exists=True, dir_okay=False))
def catalog_import(file: str, env, yes: bool) -> int:
    """Write the source, licence, vehicle, rig-revision, calibration and mount records of FILE (.yaml or .json) into
    the data lake's catalog/ (operator credentials).

    Each record is written once: one that is there with equal content is done, one that differs is refused. A mount
    is closed once, by the same record with its end; a rig has at most one open mount. A token like a VIN in an ID is
    refused (elsewhere it warns), and a source with drive_id_format readable or metadata_policy precise needs
    no_person_identifiable: true. A licence record (<source>-l<NNN>: the licence's name, URL, attribution, notice,
    citation and optional term, which the import carries with the data) names a source in the file or the catalogue
    and supersedes the record before it (docs/design/datasets.md D1).
    Each rig revision, calibration and mount must render a rig.yaml that the recording job reads. The plan is the
    launcher's DRY_RUN=1: the same checks against the catalogue (reads only) and each write it would make. Format:
    docs/design/multi-sensor-ingest.md "Catalogue records"."""
    return runner.launch([sys.executable, "-I", "bin/catalog_import.py"], {"FILE": file}, yes=yes, env=env.lake())


def _catalog_lines(got: dict, types: tuple[str, ...]) -> list[str]:
    rows = got["rows"]
    if not rows:
        return [
            f"no records in the data lake's catalog/ ({', '.join(types)})",
            "next: " + hints.cmd("data catalog import", "FILE"),
        ]
    width = max(len(r["type"]) for r in rows)
    lines = [
        f"{r['type'].ljust(width)}  {r['id']}  "
        + (r["error"] if "error" in r else "  ".join(f"{f}={r[f]}" for f in catalog_lib.FIELDS[r["type"]] if f in r))
        for r in rows
    ]
    return [
        *(line.rstrip() for line in lines),
        *(f"(catalog/{t}/: the first {catalog_lib.LIST_MAX} records)" for t in got["truncated"]),
    ]


@command(catalog, kind=READ, name="list")
@click.option(
    "--type",
    "types",
    type=click.Choice(catalog_lib.TYPES),
    multiple=True,
    help="Only these record types (repeat it) [default: every type].",
)
@kinds.json_option
def catalog_list(types: tuple[str, ...], as_json: bool, env) -> None:
    """The catalogue's records, each with its ID and main fields: sources, licences, vehicles, rig revisions,
    calibrations, mounts and drives (catalog/drives/)."""
    types = types or catalog_lib.TYPES
    got = catalog_lib.records(Reader(aws.session(env)), types)
    if as_json:
        kinds.print_json(got, masked=True)
    else:
        click.echo(mask.for_terminal("\n".join(_catalog_lines(got, types))))


@command(group, kind=RUN, name="sync-clips")
@click.option("--drive", default="drive001", show_default=True, help="The drive whose clips are copied.")
@click.option(
    "--allow-unredacted",
    is_flag=True,
    help="Required only when the drive's source has private_places: true (its clips stay unredacted).",
)
def sync_clips(drive: str, allow_unredacted: bool, env, yes: bool) -> int:
    """Copy a drive's clips from the data lake into the same keys of the artifacts bucket (operator credentials).

    A drive with a catalogue record: its window folder clips/source=<source>/drive_id=<id>/window=4s/ (the clips,
    clips.json, done/ and the sidecars). A drive copied into the data lake outside `pai data upload`: clips/<drive>/
    (the .mp4 clips, manifest.json and captions.json). Not needed with [storage.replica] enabled in pai.toml, except
    for clips that existed before, or with [storage] data_lake_read for the stages other than cosmos3 and
    cosmos3-transfer (COSMOS3_CLIP_PREFIXES of stages.py). The clips are as the lake holds them
    (unredacted unless the anonymise stage ran: [stages.anonymise] enabled); only a drive whose source has
    private_places: true needs --allow-unredacted. Buckets from the SSM contract. The plan is aws s3 sync --dryrun."""
    reader = Reader(aws.session(env))
    rec = reader.drive_record(drive)
    if reader.source_private_places((rec or {}).get("source")) and not allow_unredacted:
        raise click.UsageError(
            f"the source of drive {drive} has private_places: true, so its clips stay unredacted even "
            "after anonymisation: add --allow-unredacted to copy them into the artifacts bucket"
        )
    click.echo(
        "note: the clips are copied as the data lake holds them (unredacted unless the anonymise stage ran: "
        "[stages.anonymise] enabled)",
        err=True,
    )
    prefix = ingest.clips_prefix(rec, drive)
    src, dst = reader.bucket_or_404("lake"), reader.bucket_or_404("gpu")
    click.echo(f"s3://{src}/{prefix} -> s3://{dst}/{prefix}", err=True)
    argv = ingest.sync_clips_argv(src, dst, prefix, env.src_region, env.region)
    return runner.launch(argv, {}, yes=yes, env=env, dry={}, dry_args=["--dryrun"])


@command(group, kind=RUN)
@click.argument("path", type=kinds.AbsPath(exists=True))
@click.option(
    "--source",
    help="The drive's source (catalog/sources/<source>.json) [default: own]. Without a record: "
    "opaque drive IDs, the local file names, the date only, with a warning.",
)
@click.option(
    "--rig",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="A recording: its own rig.yaml (which topic is which sensor), checked against the recording.",
)
@click.option(
    "--drive",
    help="The drive ID instead of the one of the source's drive_id_format: lower-case letters, digits and -, 3 to 63.",
)
@click.option("--vehicle", help="The vehicle; without --rig a recording takes the mount on it that holds at its start.")
@click.option("--mount", help="A recording without --rig: this mount (<rig>-m<NNN>) instead of the one by time.")
@click.option(
    "--calibration", help="A recording without --rig: this calibration (<rig>-cal<NNN>) instead of the newest by time."
)
@click.option("--camera", help="A video: its camera ID; the file becomes <camera>.mp4.")
@click.option("--start", help="A video: its UTC start (YYYY-MM-DDThh:mm:ssZ) instead of the mp4's creation time.")
def upload(
    path: str,
    source: str | None,
    rig: str | None,
    drive: str | None,
    vehicle: str | None,
    mount: str | None,
    calibration: str | None,
    camera: str | None,
    start: str | None,
    env,
    yes: bool,
) -> int:
    """Upload a camera video (.mp4, .mov or .m4v) or a recording (its folder, or one .mcap, .db3 or .bag file) into
    the restricted bucket as one drive, with its records.

    The drive record (catalog/drives/<id>.json) claims the ID first (an ID that another drive holds gives the next
    one, with a warning), then the files go to raw/source=<source>/drive_id=<id>/ with their local names (a source with
    neutral_names: true gets part-NNNN and dir-NN), then upload.json and the private record (the local names and the
    time base). A recording's rig.yaml, --rig or the one that the catalogue's mount renders, checked against the
    recording, goes last and starts the billed recording job; a video's <camera>.mp4 goes last and starts the billed QC
    job. PhysicalAI-AV paths and links are refused. The plan is the launcher's DRY_RUN=1: the same local checks and
    catalogue reads, the drive ID and each write."""
    argv, options = ingest.upload_command(path, source, drive, vehicle, mount, calibration, camera, start, rig)
    return runner.launch(argv, options, yes=yes, env=env.lake())


def _drive_lines(r: dict) -> list[str]:
    """A recording.status drive row: each file raw/ → QC → anonymised/ → clips/, its recordings and NCore runs."""
    if r.get("imported"):
        imp = r["imported"]
        lines = [
            f"drive {r['name']}: imported scene {imp['scene'] or '-'}, clips in {imp['clips']} (the import writes them: "
            "the source is blurred by its provider or holds no people, so there is no raw/, QC or blur step)",
            "  clips: every camera cut (clips.json)"
            if r["clips_index"]
            else "  clips: no clips.json (the import is running, or it ran with --no-caption, which writes none)",
        ]
        # An import's --ncore sequence is in the GPU region's artifacts bucket, not in the restricted ncore/.
        return [*lines, "  ncore: with --ncore, the import's sequence and checks: " + hints.cmd("data sources")]
    lines = [f"drive {r['name']}: {r['uri']} (raw → QC → anonymised → clips)"]
    for f in r["files"]:
        done = [
            f"QC {f['qc'] or '-'}",
            *(["anonymised"] if f["anonymised"] else []),
            *(["clips"] if f["clips"] else []),
        ]
        lines.append(f"  {f['name']}  {', '.join(done)}" + ("  (a recording's camera)" if f["camera"] else ""))
    if r["split_incomplete"]:
        lines.append(
            f"  split incomplete: {', '.join(r['split_incomplete'])} (no done/<camera>.json; clips.json waits): "
            # every queue: with anonymisation on, the split waits for the blurred copy
            f"it waits for an earlier job, still runs, or failed: {hints.cmd('runs jobs')}"
        )
    elif r["clips_index"]:
        lines.append("  clips: every camera cut (clips.json)")
    lines += [
        f"  recording {x['name']}  " + ("probed" if x["manifest"] else "no probe manifest yet") for x in r["recordings"]
    ]
    lines += [f"  ncore {'job ' if c['job'] else ''}{c['run']}  {c['status']}  {c['time'] or '-'}" for c in r["ncore"]]
    if r.get("ncore_error"):
        lines.append(f"  ncore: {r['ncore_error']}")
    if not (r["files"] or r["recordings"]):
        lines.append("  (no files)")
    if r["truncated"]:
        lines.append("  (the listing stopped: more files than one read lists)")
    return lines


def _drive_list_lines(rows: list[dict]) -> list[str]:
    """A line per drive of recording.drives; past DRIVES_MAX, the name only."""
    if not rows:
        return ["no drives (no catalog/drives/ record that matches, and no older raw/ folder in the data lake)"]
    width, lines = max(len(r["name"]) for r in rows), []
    ready = {True: ", ncore ready", False: ", not ncore ready", None: ""}
    for r in rows:
        line = r["name"].ljust(width)
        if "videos" in r:
            line += f"  {r['videos']} video(s), {r['recordings']} recording file(s)"
            if r["verdict"]:
                line += f", recording {r['verdict']}{ready[r['ncore_ready']]}"
            if r["truncated"]:
                line += " (the listing stopped)"
            meta = ", ".join(f"{k} {r[k]}" for k in ("vehicle", "when", "campaign") if k in r)
            line += f"  [{meta}]" if meta else ""
        lines.append(line.rstrip())
    if any("videos" not in r for r in rows):
        lines.append(f"(the first {recording.DRIVES_MAX} drives summarised)")
    return [*lines, "next: " + hints.cmd("data status", drive="DRIVE")]


@command(group, kind=READ)
@click.option("--drive", help="This drive: the recording job's verdict and each file's stages.")
@click.option("--run", "run_id", help="The NCore job's checks of this run (the RUN_ID data ncore printed).")
@click.option("--vehicle", help="Only the drives of this vehicle_id (the drive's catalogue record).")
@click.option(
    "--month", help="Only the drives of this month, YYYY-MM (a drive whose source shares only the month matches too)."
)
@click.option("--campaign", help="Only the drives of this campaign (the drive's catalogue record).")
@kinds.json_option
def status(
    drive: str | None,
    run_id: str | None,
    vehicle: str | None,
    month: str | None,
    campaign: str | None,
    as_json: bool,
    env,
) -> None:
    """The recording job's verdict and the drive's files stage by stage (--drive), and the NCore job's checks (--run),
    each with the next command. A drive in the restricted bucket shows its newest extraction run and the current one
    (the newest PASS).

    With neither, every drive (the catalogue's drive records, then the data lake's older raw/): its camera videos,
    recording files and recording verdict, and its vehicle, date or month, and campaign. --vehicle, --month and
    --campaign keep the drives whose record matches all that you give (an older raw/ drive has no record and never
    matches; a filter reads the first 500 records)."""
    reader = Reader(aws.session(env))
    if not (drive or run_id):
        rows = recording.drives(reader, vehicle, month, campaign)
        if as_json:
            kinds.print_json(rows, masked=True)
        else:
            click.echo(mask.for_terminal("\n".join(_drive_list_lines(rows))))
        return
    if vehicle or month or campaign:
        raise click.UsageError(
            "--vehicle, --month and --campaign filter the drive list: use them without --drive and --run"
        )
    rows = recording.status(reader, drive, run_id)
    if as_json:
        kinds.print_json(rows, masked=True)
        return
    for r in rows:
        if r["kind"] == "drive":
            click.echo(mask.for_terminal("\n".join(_drive_lines(r))))
            continue
        if r["verdict"] is None:
            click.echo(f"{r['kind']} {r['name']}: {r['note']}")
            continue
        click.echo(
            f"{r['kind']} {r['name']}: {r['verdict']}"
            + (f" (started {r['started']})" if r["started"] else "")
            + (f" (extraction run {r['run']})" if r.get("run") else "")
        )
        if r.get("current") and r["current"] != r.get("run"):
            click.echo(f"  current: {r['current']} (the newest PASS extraction)")
        for k in recording.LISTS:
            if r[k]:
                click.echo(f"  {k}: {', '.join(r[k])}")
        for line in r.get("meaning") or ():
            click.echo(f"    {line}")
        if r["ncore_ready"] is not None:
            click.echo(f"  ncore_ready: {r['ncore_ready']}")
        if r["next"]:
            click.echo(f"next: {r['next']}")


@command(group, kind=READ)
@click.argument("drive", metavar="DRIVE")
@click.option(
    "--split",
    "split_csv",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="A split file (drive,set,scene CSV): the held-out step gives the drive's set.",
)
@kinds.json_option
def readiness(drive: str, split_csv: str | None, as_json: bool, env) -> None:
    """Which study steps DRIVE supports, before any GPU spend: one line per step (yes, limited, no or unknown, with
    the reason), then the next plan.

    The steps: ncore, poses, nurec lidar, nurec scene, closed loop (the ego box, the cameras of the bundled drivers,
    their frame size, the ground), actors, map, log-to-sim, open loop, transfer, training, held out (with --split) and
    odd (the windows captioned). Reads only: the drive record, the current extraction's verdict.json, rig.json and
    calibration.json, the newest PASS NCore run's checks.json and its copy in the artifacts bucket of --region (a
    dataset import's NCore copy is only there, with no extraction: its own checks.json verdict counts, and a copy
    that failed gives its reasons; a camera video upload and a dataset import get no recording verdict and no
    rig.json, so the steps that need them say so), the
    newest succeeded NuRec and auto-label runs whose status record lists the drive, the maps under
    datasets/maps/DRIVE/ and the drive's clip windows with their caption files. It prints states, counts and IDs,
    never a result value."""
    got = readiness_lib.report(Reader(aws.session(env)), drive, split_csv)
    if as_json:
        kinds.print_json(got, masked=True)
    else:
        click.echo(mask.for_terminal("\n".join(readiness_lib.lines(got))))


@command(group, kind=READ)
@click.argument("drive", metavar="DRIVE")
@kinds.json_option
def find(drive: str, as_json: bool, env) -> None:
    """Everything that came from DRIVE: its prefixes in the restricted bucket, the data lake and the artifacts bucket
    (also the replica of clips/, and the artifacts bucket of each other GPU region of the SSM contract), the runs whose
    register record lists it and the runs below them (parents, or a datasets/ copy that they read), the datasets/
    copies of those runs (data sync-ncore's datasets/ncore/<seq>/<run>/, the label sets, the sample sets of data
    sync-samples and the Flywheel export versions that name one of them or the drive), and the stores that need a
    manual step. Every version, delete marker
    and open multipart upload is counted; the output ends with a find digest (to compare two finds; the erase prints
    its own plan digest).

    Reads only, with the operator's credentials (ListObjectVersions and ListMultipartUploads on the buckets, the status
    and register records of the data lake). An erased drive, whose record keeps no source, is still found by its keys. The scan reads each status
    record and its register record, so a large catalogue takes minutes. The manual steps: the desktop, the search documents and MLflow."""
    got = erasure.find(Reader(aws.session(env)), drive)
    if as_json:
        kinds.print_json(got, masked=True)
    else:
        click.echo(mask.for_terminal("\n".join(erasure.lines(got))))


@command(group, kind=READ, name="erase-verify")
@click.argument("drive", metavar="DRIVE")
@kinds.json_option
def erase_verify(drive: str, as_json: bool, env) -> None:
    """Prove that an erased DRIVE has no object, version, delete marker, open upload, record or run left. Exit 1 when
    it is not proven.

    Reads only, with the operator's credentials, and writes nothing: it reads the tombstone
    catalog/erasures/drive-<id>.json (status done) and the drive record (the erased stub), runs the scan of data find
    again with the tombstone's source and run IDs (every version and open multipart upload in the three buckets, the
    clips replica and the datasets/ copies of the runs), and prints the regions and the buckets that it checked, the
    counts that the erase wrote into the tombstone and the stores that stay until they expire or you delete them (the
    desktop, the search documents, MLflow, the access logs and the inventory). It checks the artifacts bucket of every
    GPU region of the SSM contract (base/gpu-regions, [global] gpu_regions): the erase reaches that of --region only, so
    delete by hand what it lists in another region."""
    got = erasure.verify(Reader(aws.session(env)), drive)
    if as_json:
        kinds.print_json(got, masked=True)
    else:
        click.echo(mask.for_terminal("\n".join(erasure.verify_lines(got))))
    if not got["ok"]:
        raise click.exceptions.Exit(1)


@command(group, kind=READ, name="pii-report")
@click.option(
    "--limit",
    type=click.IntRange(1, piireport.LIMIT_MAX),
    default=piireport.LIMIT,
    show_default=True,
    help="Objects sampled in each prefix (the newest).",
)
@kinds.json_option
def pii_report(limit: int, as_json: bool, env) -> None:
    """Objects whose pai-pii tag is missing, invalid or different from the class of their run's outputs.

    Reads a sample with the operator's credentials: the newest objects of each prefix that can hold drive data in the data
    lake and the artifacts bucket (GetObjectTagging, current versions). In a run folder or checkpoints/ the class is
    compared with pii_out of the run's register record; elsewhere only a missing or invalid tag is reported. A run that
    ended without its end-of-run tag shows as untagged. The S3 Metadata inventory has every version."""
    got = piireport.report(Reader(aws.session(env)), limit)
    if as_json:
        kinds.print_json(got, masked=True)
    else:
        click.echo(piireport.terminal(got))


@command(group, kind=READ)
@kinds.json_option
def sources(as_json: bool, env) -> None:
    """Each source: its licence and term, its origin, its profile, what its drives hold and how many there are.

    One block per source record (catalog/sources/) and per source that a drive names. The profile
    (docs/design/datasets.md D10) is the newest import run's, else this checkout's adapter's, else that of the catalogue
    rigs of its drives; every value is a fact or unknown. The origin is hf, s3_public, https_public, staged, upload or unknown. The
    counts sum each drive once (an imported drive's measured
    facts and NCore check, the duration of a drive of your own). The caption coverage and the tag values come from one
    listing of the source's clips, a read of their first captions.json files (a caption that the text check withheld
    counts as none) and a sample of the tags.json beside the captions that count. Reads only, with the operator's
    credentials."""
    got = lib_sources.sources(Reader(aws.session(env)))
    if as_json:
        kinds.print_json(got, masked=True)
    else:
        click.echo(mask.for_terminal("\n".join(lib_sources.lines(got))))


@command(group, kind=READ)
@click.option("--source", "sources_", multiple=True, help="Only the clips of this source (repeat for more).")
@click.option("--vehicle", "vehicles", multiple=True, help="Only the clips of this vehicle_id (repeat for more).")
@click.option(
    "--rig",
    "rigs",
    multiple=True,
    help="Only the clips of this rig ID or rig revision <rig_id>-r<NN> (repeat for more).",
)
@click.option(
    "--odd",
    "odd_file",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="A target ODD (YAML: odd: with its name and match, require: the hours or windows of each tag value; "
    "example: docs/examples/odd-urban-day.yaml): each requirement with what the data holds and its gap.",
)
@kinds.json_option
def coverage(
    sources_: tuple[str, ...],
    vehicles: tuple[str, ...],
    rigs: tuple[str, ...],
    odd_file: str | None,
    as_json: bool,
    env,
) -> None:
    """The ODD coverage of the data: for each field and value of the tag schema, the windows and hours of the clips
    that hold it, per source and in total, and each field's share of unknown. Exit 1 when --odd has a requirement that
    is not met.

    The basis is the clip tags in the live search index (a tag model writes them from each clip's caption), so the
    counts are as of the last search embed: the first line names that run. A window counts once over its cameras,
    and a value holds for it when one camera's tags give it. With --odd: the requirements of the file, judged on the
    clips of its match that --source, --vehicle and --rig keep. --json: the document of pipeline_cli/lib/coverage.py
    (docs/datasets.md). Reads only, with the operator's credentials: one listing of the index's metadata (ListVectors,
    no vectors) and the status records of the embed runs."""
    got = coverage_lib.coverage(Reader(aws.session(env)), sources_, vehicles, rigs, odd_file)
    if as_json:
        kinds.print_json(got, masked=True)
    else:
        click.echo(mask.for_terminal("\n".join(coverage_lib.lines(got))))
    if got["odd"] and not got["odd"]["met"]:
        raise click.exceptions.Exit(1)


@command(group, kind=RUN)
@click.argument("drive", metavar="DRIVE")
@click.option(
    "--plan-digest",
    "PLAN_DIGEST",
    metavar="DIGEST",
    help="The digest that the plan printed. --yes needs it, so that the start matches the reviewed plan.",
)
def erase(drive: str, env, yes: bool, **options) -> int:
    """Delete a whole drive: every version of its data, its runs and their records (operator credentials; cannot be
    undone).

    The plan counts every version, delete marker and open upload in the restricted bucket, the data lake and the
    artifacts bucket (the replica of clips/ included), lists each run of the drive and below it (parents, or a
    datasets/ copy that it read; from the write-once register records), the datasets/ copies of those runs (data
    sync-ncore's NCore copies, the label sets, the sample sets of data sync-samples and the Flywheel export versions
    that name one of them or the drive, deleted whole; it reads each file that decides this whole and stops at
    one that is too large) and the active work, names each of
    those runs that other drives went into too (the erase deletes it whole), and prints a plan digest. --yes
    --plan-digest DIGEST then: writes the tombstone
    catalog/erasures/drive-<id>.json and sets the drive record to erasing (every writer stops on the drive), stops the
    active work on its real backend, waits 16 minutes (the guard cache, the longest Lambda timeout), deletes by version,
    scans until two scans in a row find nothing, then keeps only {drive_id, status: erased, erasure_id} and writes the
    tombstone done with its counts. To resume a stopped erasure, run the plan again and start it with its new digest
    (the fence and the deletes change it). The desktop, the search documents, MLflow runs and other datasets/ folders
    copied from the drive by hand are manual steps (data find lists them); an erased drive ID stays reserved. Whole
    drives only. It
    reaches the artifacts bucket of --region only: run folders and ncore/ or clips/ copies in the artifacts buckets of
    other GPU regions ([global] gpu_regions) are a manual step, and a second erase is refused once the tombstone is done
    (data find and data erase-verify list them)."""
    plan_digest = options.get("PLAN_DIGEST")
    if yes and not plan_digest:
        raise click.UsageError(
            "--yes needs --plan-digest DIGEST: the digest of the plan (run the command without --yes)"
        )
    return runner.launch(
        ERASE_LAUNCHER, {"DRIVE": drive, **({"PLAN_DIGEST": plan_digest} if plan_digest else {})}, yes=yes, env=env
    )


@command(group, kind=RUN)
@click.argument("drive", metavar="DRIVE")
@click.option(
    "--days",
    "DAYS",
    type=click.IntRange(1, 30),
    default=7,
    show_default=True,
    help="Days that the restored copies stay readable.",
)
def restore(drive: str, env, yes: bool, **options) -> int:
    """Restore the archived payloads of DRIVE: raw/, extracted/ and ncore/ of the restricted bucket (operator credentials).

    A payload that no one read for 365 days moves to an Archive Access tier, and a read of it fails with InvalidObjectState
    until it is restored. The plan lists the objects of 128 KB or more (smaller ones never archive), reads the restore
    events of the log group /aws/events/pai-auto/restore and shows how many are back. --yes calls RestoreObject (Tier
    Standard) on each one; an object in an active tier or on its way is counted, not an error. Retrieval takes 3 to 5
    hours from Archive Access and 12 hours from Deep Archive Access, and is billed per GB. Refused above 50,000 objects."""
    return runner.launch(RESTORE_LAUNCHER, {"DRIVE": drive, "DAYS": str(options["DAYS"])}, yes=yes, env=env)


@command(group, kind=RUN)
@click.option("--drive", "DRIVE", required=True, help="A drive whose recording job passed (data status --drive).")
@click.option("--start-s", "START_S", type=click.IntRange(min=0), help="Window start, whole seconds (sends START_S).")
@click.option(
    "--duration-s",
    "DURATION_S",
    type=click.IntRange(min=0),
    help="Window length, whole seconds (sends DURATION_S). Default window: ncore_convert.py's.",
)
def ncore(env, yes: bool, **_options) -> int:
    """Convert one window of a passed recording into NCore (a billed Fargate job; prints RUN_ID).

    The drive's current extraction (its newest PASS extraction run) must be NCore-ready: the launcher checks it as the
    job does and submits nothing otherwise, nor, with [stages.anonymise] enabled = true, before the anonymise job has
    written the
    blurred video of each camera that the verdict passed. START_S counts from the drive's time base. The output is
    ncore/source=<source>/drive_id=<drive>/run_id=<run>/ of the restricted bucket, checks/checks.json last. The plan
    is its DRY_RUN=1: the same checks, then the run ID's records and the job that it would submit."""
    return runner.launch([*NCORE_LAUNCHER, "ncore"], kinds.given(), yes=yes, env=env.lake())


@command(group, kind=RUN, name="ncore-export")
@click.option("--drive", "DRIVE", required=True, help="The drive of the NCore run.")
@click.option("--run", "RUN", help="The NCore run (the RUN_ID data ncore printed) [default: the drive's newest PASS].")
@click.option(
    "--allow-unredacted", is_flag=True, help="Required: the run holds unredacted camera frames, poses and places."
)
def ncore_export(env, yes: bool, allow_unredacted: bool, **_options) -> int:
    """Copy a PASS NCore run into the artifacts bucket of --region for NuRec and auto-labelling (a billed Fargate job;
    prints RUN_ID).

    The export job copies the sequence, georeference.json, the projection images and last checks.json from the
    restricted bucket's ncore/source=<source>/drive_id=<drive>/run_id=<run>/ to the same keys; only its role reads that
    payload. It prints the launch nurec / launch autolabel values (DATASET_S3 is the copy's sequence/). A copy that is
    there is not copied again. The plan is the launcher's DRY_RUN=1: the same checks and each file that it would copy."""
    if not allow_unredacted:
        raise click.UsageError(
            "an NCore run holds unredacted frames, poses and places: add --allow-unredacted to copy "
            "it into the artifacts bucket"
        )
    return runner.launch([*NCORE_LAUNCHER, "export"], {**kinds.given(), "ALLOW_UNREDACTED": "1"}, yes=yes, env=env)


@command(group, kind=RUN, name="sync-ncore")
@click.argument("ref", metavar="transfer/RUN|cosmos3/RUN")
@click.option("--preset", "PRESET", help="One preset of the transfer run [default: every PASS preset].")
def sync_ncore(ref: str, env, yes: bool, **_options) -> int:
    """Copy the PASS NCORE_OUT=1 sequences of a transfer run into the artifacts bucket's datasets/ncore/ (operator
    credentials).

    transfer/RUN or cosmos3/RUN: a launch transfer or launch cosmos3-transfer run (its transfer or cosmos3 run folder).
    The NCore run of your recording goes to the artifacts bucket with data ncore-export. Only a PASS sequence's
    listed files are copied. The plan is the launcher's DRY_RUN=1: the same checks and plan, then each copy it would
    make."""
    try:
        d, run = prefixes.parse_ref(ref)
    except ValueError:
        d = None
    if d == "ncore":
        raise click.UsageError(
            "an NCore run of data ncore goes to the artifacts bucket with "
            + hints.cmd("data ncore-export", drive="DRIVE", run=run, allow_unredacted=True)
        )
    if d not in SYNC_NCORE:
        raise click.BadParameter("transfer/<run> or cosmos3/<run>", param_hint="REF")
    options = kinds.given()
    options[SYNC_NCORE[d]] = run
    return runner.launch(["bin/recording.sh", "sync-ncore"], options, yes=yes, env=env)


@command(group, kind=RUN, name="promote-export")
@click.argument("run_id", metavar="RUN_ID")
def promote_export(run_id: str, env, yes: bool) -> int:
    """Copy an Alpamayo export build into models/alpasim/alpamayo-edge/RUN_ID/ for AlpaSim (operator credentials).

    RUN_ID: a SUCCEEDED launch alpamayo-export --write-plugin run whose accuracy was measured. A destination that
    holds anything is refused: a promoted build is never overwritten. The plan is the launcher's DRY_RUN=1: the same
    checks, the source and destination, the wheel and its sha256, the accuracy file to review first and each copy.
    --yes copies, checks the copy and prints the launch alpasim line."""
    promote.check_run_id(run_id)
    st = promote.state(Reader(aws.session(env)), run_id)
    if not st["ok"]:
        raise Forbidden("refused (nothing was copied): " + "; ".join(st["reasons"]))
    return runner.launch([promote.LAUNCHER], {"RUN": run_id}, yes=yes, env=env)


@command(group, kind=RUN)
@click.argument("source", metavar="SOURCE")
@click.argument("path", metavar="PATH", type=kinds.AbsPath(exists=True, file_okay=False))
def stage(source: str, path: str, env, yes: bool) -> int:
    """Stage a local copy of a public dataset that a person downloads (a form, an e-mail, a link), in the provider's
    own layout, as its origin raw/source=<SOURCE>/origin/ of the restricted bucket (operator credentials). An optional
    helper: aws s3 sync PATH to that prefix does the same.

    PATH is the dataset's folder. The source's adapter checks it against its layout first and names what is missing
    or wrong; a symbolic link is refused. Each file goes up under its path, and a file there with the same size is
    skipped. No pin: the import job's run.json lists each file that it reads. The plan is the launcher's DRY_RUN=1:
    the same local checks, the listing of the origin and each upload (docs/design/datasets.md D2)."""
    argv, options = ingest.stage_command(source, path)
    return runner.launch(argv, options, yes=yes, env=env.lake())


@command(group, kind=RUN, name="import")
@click.argument("source", metavar="SOURCE")
@click.option("--scenes", "SCENES", help="Scene IDs of the origin, separated by commas.")
@click.option(
    "--manifest",
    "MANIFEST",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="A file of scene IDs, one a line (# starts a comment).",
)
@click.option("--limit", "LIMIT", type=click.IntRange(min=1), help="The first N scenes of the origin.")
@click.option("--cameras", "CAMERAS", help="front, all, or camera IDs separated by commas [default: front].")
@click.option(
    "--window",
    "WINDOW",
    type=click.IntRange(1, 9999),
    help="The clip window in seconds [default: 4]; another one needs --no-caption.",
)
@click.option(
    "--no-caption",
    "NO_CAPTION",
    is_flag=True,
    help="Write no clips.json in the data lake, so that no caption job starts (an import again without it writes it).",
)
@click.option(
    "--ncore",
    "NCORE",
    is_flag=True,
    help="Also write each scene as an NCore sequence into the artifacts bucket of --region (a scene of an "
    "unredacted source with [stages.anonymise] enabled = true: after its anonymise jobs, from the blurred video).",
)
@click.option(
    "--pin",
    "PIN",
    is_flag=True,
    help="Only make the pins of the scenes (an adapter whose origin only the job reaches, such as tartan): the job "
    "writes their pins.toml lines to pins.txt of its run folder, and nothing else.",
)
def data_import(source: str, env, yes: bool, **_options) -> int:
    """Import scenes of a public dataset as drives of the clip layout (a billed Batch array job on Fargate; prints
    each RUN_ID).

    It refuses a source without an adapter, a source record or a licence record (the import names it in each
    sidecar), a source that was erased, a staged origin that is not the adapter's layout (the plan names what is
    missing or wrong) and a fetched origin without its pins in pins/. A source of pii redacted or none
    goes to the data lake's clips/ (docs/design/datasets.md D1-D3). Nothing is refused for a licence's content: an
    ended term is a warning. The plan is the launcher's DRY_RUN=1: the licence record (ID, licence, URL, attribution,
    notice, citation, term), the scenes and shards, the bytes, the job-hour bound, the target prefixes and the caption
    jobs that clips.json starts (one per drive, unless --no-caption or [stages.captions] enabled = false)."""
    argv, options = ingest.import_command(source)
    return runner.launch(argv, {**options, **kinds.given()}, yes=yes, env=env)


@command(group, kind=RUN, name="upload-samples")
@click.argument("folder", metavar="DIR", type=kinds.AbsPath(exists=True, file_okay=False))
@click.option(
    "--name",
    "NAME",
    required=True,
    help="The set's name (datasets/alpamayo2edge/samples/<NAME>/): 1-64 letters, digits, _ and -.",
)
def upload_samples(folder: str, env, yes: bool, **_options) -> int:
    """Upload an operator sample set for the Alpamayo 2 Edge bench to the artifacts bucket (operator credentials).

    DIR holds one <sample-id>/ folder per sample, with sample.json and its frames (the sample-set format:
    docs/design/alpamayo2-edge.md, D10).
    The key is datasets/alpamayo2edge/samples/<NAME>/<sha256>/, the sha256 of the manifest of every file. The plan is
    the launcher's DRY_RUN=1: the bench's own check of the set (schema, shapes, the six cameras and 22 frames, the
    images, the sha256s), the key and the copies; it reads only the bucket name and whether the set is there. --yes
    uploads the samples, then manifest.json, and prints the --samples value of launch alpamayo-bench."""
    return runner.launch(UPLOAD_SAMPLES_LAUNCHER, {"DIR": folder, **kinds.given()}, yes=yes, env=env)


_SEQUENCE_S3 = click.option(
    "--sequence-s3",
    "SEQUENCE_S3",
    metavar="S3_URI",
    help="In place of --drive and --run: an NCore sequence folder of the artifacts bucket of --region, "
    "s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive>/run_id=<run>/sequence/ (a dataset import's "
    "sequence) or s3://<artifacts-bucket>/datasets/<folder>/ (a sequence of your own), as launch nurec --dataset-s3 takes it.",
)


@command(group, kind=RUN)
@click.option("--drive", "DRIVE", help="The drive of the NCore run (with --run).")
@click.option("--run", "RUN", help="A PASS NCore run of the drive (the RUN_ID data ncore printed).")
@_SEQUENCE_S3
@click.option(
    "--t0",
    "T0",
    metavar="S[,S...]",
    help="Each sample's t0: seconds after the sequence's first rig pose, at least 2 s in and 6.4 s before "
    "its end (1 to 50, to the millisecond). Required for --format bench.",
)
@click.option(
    "--format",
    "FORMAT",
    type=click.Choice(["bench", "recipe"]),
    help="bench: a bench sample set [default]; recipe: the whole sequence of --sequence-s3 as the driving data of "
    "the Alpamayo 2 Edge SFT recipe (its Tartan layout: the front camera and the rig poses), no --t0.",
)
@click.option("--name", "NAME", required=True, help="The set's name: 1-64 letters, digits, _ and -.")
@click.option(
    "--front-camera",
    "FRONT_CAMERA",
    metavar="CAMERA",
    help="The sequence's camera that fills the front wide slot (CAMERA_FRONT_WIDE_120FOV), with its own "
    "calibration, when the sequence has no camera_front_wide_120fov: camera_front of a Boreas import, "
    "ring_front_center of an Argoverse 2 import.",
)
@click.option(
    "--allow-unredacted",
    is_flag=True,
    help="Required: the sequence holds unredacted camera frames, poses and places.",
)
def samples(env, yes: bool, allow_unredacted: bool, **_options) -> int:
    """Make an Alpamayo 2 Edge bench sample set from an NCore sequence, one sample per t0 (a billed Fargate job;
    prints RUN_ID).

    The sequence is a PASS NCore run of your drive in the restricted bucket (--drive --run), or a sequence folder
    of the artifacts bucket of --region (--sequence-s3): an imported drive's sequence/ (data import --ncore; a PASS
    checks.json beside it) or a folder of your own under datasets/ (no checks.json: the span comes from its meta .json and
    the job checks the poses). A PhysicalAI-AV sequence is refused. A mode of the ncore-export job (its role reads the
    restricted ncore/ and the NCore store files of the artifacts bucket, and writes only its ncore/*): per t0, 20 rig
    poses from t0 - 1.9 s at 0.1 s and the logged positions to t0 + 6.4 s in the rig frame at t0, the frames of the
    cameras with a name of upstream's profile at the loader's request times (the others a uniform fill), their
    pinhole calibration and a navigation text from the logged path. The set passes the bench's checks, then goes to
    ncore/source=<source>/drive_id=<drive>/run_id=<run>/samples/<NAME>/ (a folder of datasets/:
    ncore/datasets/<folder>/samples/<NAME>/), manifest.json last; data sync-samples copies it into datasets/. The plan
    is the launcher's DRY_RUN=1: the checks.json, the meta .json, each t0 against the pose span, the cameras, the
    stores that the job reads and whether the set is there.

    --format recipe writes the whole sequence in the layout of the SFT recipe's TartanDriveDataset to recipe/<NAME>/
    beside the set prefix (recipe.json last: the recording and its time span for the recipe's split manifest)."""
    if (_options.get("FORMAT") or "bench") == "bench" and not _options.get("T0"):
        raise click.UsageError("--t0 is required for a bench sample set (--format recipe takes none)")
    if not allow_unredacted:
        raise click.UsageError(
            "an NCore sequence holds unredacted frames, poses and places: add --allow-unredacted to make "
            "a sample set from it in the artifacts bucket"
        )
    return runner.launch([*NCORE_LAUNCHER, "samples"], {**kinds.given(), "ALLOW_UNREDACTED": "1"}, yes=yes, env=env)


@command(group, kind=RUN, name="sync-samples")
@click.option("--drive", "DRIVE", help="The drive of the set (with --run).")
@click.option("--run", "RUN", help="The NCore run that data samples made the set from.")
@_SEQUENCE_S3
@click.option("--name", "NAME", required=True, help="The set's name (data samples --name).")
def sync_samples(env, yes: bool, **_options) -> int:
    """Copy a sample set that data samples made into datasets/alpamayo2edge/samples/<NAME>/<sha256>/ of the artifacts
    bucket, where the bench reads it (operator credentials).

    No role writes datasets/: the source is the set that data samples staged in the same bucket, from --drive --run
    or --sequence-s3 as data samples took them (ncore/…/run_id=<RUN>/samples/<NAME>/, or for a folder of datasets/
    ncore/datasets/<folder>/samples/<NAME>/), whose manifest must name the drive and the run, or the folder. The plan
    is the launcher's DRY_RUN=1: the manifest, the key of its sha256 and each copy. --yes downloads the set, runs the
    bench's full check, uploads exactly its files with the tag pai-pii=unredacted, manifest.json last, and prints the
    --samples value of launch alpamayo-bench. data find and data erase find the copy by the drive, or by a run ID in
    the folder's key."""
    return runner.launch([*UPLOAD_SAMPLES_LAUNCHER, "sync"], kinds.given(), yes=yes, env=env)


_DIR = click.option(
    "--dir",
    "DIR",
    required=True,
    type=kinds.AbsPath(exists=True, file_okay=False),
    help="The folder with face.jit and lp.jit (the EgoBlur Gen2 models).",
)


@command(group, kind=OFFLINE, name="anonymise-stage")
@_DIR
def anonymise_stage(**_options) -> int:
    """Check the EgoBlur Gen2 models for [stages.anonymise] enabled = true and print the pai.toml line (no AWS).

    Checks face.jit and lp.jit against the pins (or the override in pai.toml) and fetches the two self-test images into
    the folder."""
    return runner.run(["bin/anonymise-models.sh", "stage"], kinds.given())


@command(group, kind=RUN, name="anonymise-upload")
@_DIR
def anonymise_upload(env, yes: bool, **_options) -> int:
    """Upload the checked models and self-test images to the data lake's models/anonymise/egoblur-gen2/.

    Run anonymise-stage first. The plan is the launcher's DRY_RUN=1: the same checks and the copies it would make."""
    return runner.launch(["bin/anonymise-models.sh", "upload"], kinds.given(), yes=yes, env=env.lake())


COMMANDS = (group,)
