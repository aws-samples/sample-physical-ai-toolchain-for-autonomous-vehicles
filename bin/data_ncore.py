#!/usr/bin/env python3
"""data_ncore.py — the CLI's data ncore, data ncore-export and data samples (docs/design/multi-sensor-ingest.md)

  DRIVE=<drive> [START_S=<s>] [DURATION_S=<s>] [REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/data_ncore.py ncore
  DRIVE=<drive> [RUN=<NCore run>] ALLOW_UNREDACTED=1 [REGION=<GPU region>] [SRC_REGION=<data-lake region>] [DRY_RUN=1] \\
      python3 -I bin/data_ncore.py export
  DRIVE=<drive> RUN=<NCore run> | SEQUENCE_S3=s3://<artifacts-bucket>/<folder>/, then T0=<s>[,<s>…] (bench), or with
      SEQUENCE_S3 only FORMAT=recipe | FORMAT=labelling [FRAMES=<n>] [NO_CAMERAS=1]; NAME=<name> [FRONT_CAMERA=<camera>]
      ALLOW_UNREDACTED=1 [REGION=<GPU region>] [SRC_REGION=<data-lake region>] [DRY_RUN=1] \\
      python3 -I bin/data_ncore.py samples

ncore converts the drive's newest PASS extraction (Fargate On-Demand, billed); its checks are the NCore job's own
(ncore_convert). START_S counts from the drive's time base, T0 from the sequence's first rig pose. With
-c anonymise=true it refuses until the anonymise job, some minutes after QC, has written the blurred videos. export
and samples need ALLOW_UNREDACTED=1: they put unredacted data into the compute zone. The jobs write checks.json or
manifest.json last: a copy or a set that has it is not made again. A PhysicalAI-AV sequence is refused: a set's
outputs are operator data, not confidential. The operator's credentials only read records and listings, and write
only the run's register and status records: the jobs' roles read the payloads. DRY_RUN=1: the same checks and reads,
no record and no job.
Exit codes: 0 submitted (or nothing to do), 1 an AWS call failed, 2 refused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The command name for hints, by path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
NCORE_WAIT_MIN, EXPORT_WAIT_MIN = 120, 60  # the job timeouts of stacks/ingest_stack.py (the register's deadline)
READ_MAX = 128 * 1024  # stacks/layout.py READABLE_MAX_BYTES
META_MAX = 1 << 20  # a sequence folder's meta .json
S3_FOLDER = re.compile(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(.+/)")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("pai_run_catalog", "scripts/run_catalog.py")
L = RC.L
NC = _load("pai_ncore_convert", "containers/recording/ncore_convert.py")
SM = _load("pai_ncore_samples", "containers/recording/ncore_samples.py")
SRC = _load("pai_sources", "scripts/lineage/sources.py")  # the one rule of what PhysicalAI-AV data is
CONFIDENTIAL = (
    "PhysicalAI-AV data: a sample set's outputs are operator data; the bench runs PhysicalAI-AV on its events"
)


class Refused(Exception):
    """A reason not to start (nothing is written)."""


def contract(component: str, key: str, region: str) -> str:
    """An SSM contract value in region, '' when unreadable (bin/lib/contract.sh prints the AWS error)."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def lake_missing(region: str) -> str:
    """Why the data lake buckets cannot be read (bin/lib/contract.sh pai_lake_missing)."""
    return (
        f"the data lake buckets (SSM /pai-auto/datalake/bucket, restricted-bucket) could not be read in "
        f"{region or 'the default region'}: PhysicalAiAutoDataLake is not deployed there, or AWS was not reached "
        "(the warning above)"
    )


def anonymises(region: str) -> bool:
    """Whether the contract has the anonymise queue (-c anonymise=true). Other SSM errors raise (fail closed)."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "find", "ingest", "anonymise-job-queue"],
        env=env,
        capture_output=True,
        text=True,
    )
    if got.returncode not in (0, 1):
        raise RuntimeError(
            f"cannot tell whether PhysicalAiAutoIngest anonymises the camera videos: {got.stderr.strip()[:300]}"
        )
    return got.returncode == 0


def anonymise_waiting(s3, lake: str, restricted: str, source: str, drive: str, ext: str) -> list[str]:
    """The passed cameras of run ext whose blurred video the NCore job would still refuse (ncore_convert)."""
    verdict = get_json(s3, restricted, L.extracted_record_key(source, drive, ext, "verdict.json")) or {}
    rig_doc = get_json(s3, restricted, L.extracted_record_key(source, drive, ext, "rig.json")) or {}
    anonymised = L.drive_prefix("anonymised", source, drive)
    return NC.anonymised_waiting(
        rig_doc,
        lambda cid: get_json(s3, lake, f"{anonymised}{cid}.mp4.anon.json"),
        f"s3://{restricted}/{L.drive_prefix('extracted', source, drive, ext)}",
        NC.passed_cameras(verdict),
    )


def _code(e: BaseException) -> str:
    return str(getattr(e, "response", {}).get("Error", {}).get("Code", "")) if hasattr(e, "response") else ""


def get_json(s3, bucket: str, key: str):
    """The JSON object at key (at most READ_MAX bytes), None when there is none."""
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read(READ_MAX + 1)
    except Exception as e:  # noqa: BLE001
        if _code(e) in ("NoSuchKey", "404", "NotFound"):
            return None
        raise
    doc = json.loads(body) if len(body) <= READ_MAX else None
    return doc if isinstance(doc, dict) else None


def run_ids(s3, bucket: str, prefix: str) -> list[str]:
    """The run IDs of the run_id=<id>/ folders under prefix, newest first."""
    out, kw = [], {"Bucket": bucket, "Prefix": prefix, "Delimiter": "/"}
    while True:
        r = s3.list_objects_v2(**kw)
        for p in r.get("CommonPrefixes") or ():
            rid = p["Prefix"][len(prefix) :].removeprefix("run_id=").rstrip("/")
            if L.RUN_ID_RE.fullmatch(rid):
                out.append(rid)
        if not r.get("IsTruncated"):
            return sorted(out, reverse=True)
        kw["ContinuationToken"] = r["NextContinuationToken"]


def drive_record(s3, lake: str, drive: str) -> dict:
    """The catalogue record of an active drive with a valid source, else Refused."""
    rec = get_json(s3, lake, L.drive_key(drive))
    if rec is None or rec.get("drive_id") != drive or not L.SOURCE_RE.fullmatch(str(rec.get("source"))):
        raise Refused(f"{drive}: no drive record in the catalogue ({CLI} data catalog list --type drives)")
    if rec.get("status") != "active":
        raise Refused(f"{drive}: the drive is {rec.get('status')}")
    return rec


def drive_source(s3, lake: str, drive: str) -> str:
    return drive_record(s3, lake, drive)["source"]


def current_extraction(s3, restricted: str, source: str, drive: str) -> tuple[str, list[str]]:
    """(the newest PASS extraction run, else the newest with a verdict; why it cannot be converted)."""
    rid_v = [
        (rid, get_json(s3, restricted, L.extracted_record_key(source, drive, rid, "verdict.json")))
        for rid in run_ids(s3, restricted, L.drive_prefix("extracted", source, drive))
    ]
    done = [(rid, v) for rid, v in rid_v if v is not None]
    if not done:
        raise Refused(
            f"{drive}: no extraction with a verdict yet (the recording job writes it after {CLI} data upload; "
            f"check: {CLI} data status --drive {drive})"
        )
    rid, v = next(((rid, v) for rid, v in done if v.get("verdict") == "PASS"), done[0])
    return rid, NC.verdict_reasons(v, drive, rid)


def ncore_run(s3, restricted: str, source: str, drive: str, run: str | None) -> tuple[str, dict, list[str]]:
    """(run, else the newest PASS NCore run; its checks.json; the files to copy). Refused unless a PASS."""
    rids = [run] if run else run_ids(s3, restricted, L.drive_prefix("ncore", source, drive))
    docs = [(rid, get_json(s3, restricted, L.ncore_checks_key(source, drive, rid))) for rid in rids]
    rid, doc = next(
        ((rid, d) for rid, d in docs if d is not None and d.get("verdict") == "PASS"),
        next(((rid, d) for rid, d in docs if d is not None), (run, None)),
    )
    if doc is None:
        raise Refused(
            f"{drive}: no NCore run with a checks.json{' ' + run if run else ''} yet (check: {CLI} data "
            f"status --drive {drive})"
        )
    if doc.get("source") != source or doc.get("drive") != drive:
        raise Refused(f"{rid}: checks.json names another drive")
    files, errors = NC.export_files(doc, rid)
    if errors == ["sequence_sha256"]:  # a PASS with every other name by the rules
        raise Refused(
            f"{rid}: checks.json has no sequence_sha256 (the sha256 of the sequence's file list), so the "
            f"copy cannot check the files: convert the window again with {CLI} data ncore --drive {drive}"
        )
    if errors:
        raise Refused(
            f"{rid}: only a PASS conversion is copied ({', '.join(errors)}); its reasons: {CLI} data status --run {rid}"
        )
    return rid, doc, files


def allocate(lake: str, region: str, stage: str, wait_min: int, params: dict, command: str | None = None) -> str:
    """The run ID with its register and status records: every start needs them."""
    got = RC.allocate(
        RC.Boto3Store(lake, region),
        stage=stage,
        job=stage,
        region=region,
        launcher="bin/data_ncore.py",
        command=command or f"data {'ncore' if stage == 'ncore' else 'ncore-export'}",
        backend="batch",
        wait_min=wait_min,
        max_skew_s=RC.stages().CLOCK_SKEW_S,
        params=params,
    )
    return got.run_id


def _submit(batch, queue: str, jobdef: str, name: str, values: dict) -> str:
    env = [{"name": k, "value": v} for k, v in values.items() if v]
    return batch.submit_job(
        jobName=name, jobQueue=queue, jobDefinition=jobdef, containerOverrides={"environment": env}
    )["jobId"]


def _ingest(region: str, key: str) -> str:
    value = contract("ingest", key, region)
    if not value:
        raise Refused(
            f"no {key} in {region or 'this region'}: set [stages.recordings] enabled = true in pai.toml, then deploy "
            "PhysicalAiAutoIngest"
        )
    return value


def cmd_ncore(env, clients) -> int:
    drive, start, duration = env.get("DRIVE", ""), env.get("START_S", ""), env.get("DURATION_S", "")
    region, dry = env.get("REGION", ""), env.get("DRY_RUN") == "1"
    if not L.DRIVE_ID_RE.fullmatch(drive) or NC.window_args(drive, start or "0", duration or str(NC.WINDOW_S)) is None:
        raise Refused(f"DRIVE={drive[:80]!r} START_S={start!r} DURATION_S={duration!r}: a drive ID and whole seconds")
    lake, restricted = contract("datalake", "bucket", region), contract("datalake", "restricted-bucket", region)
    if not (lake and restricted):
        raise Refused(lake_missing(region))
    queue, jobdef = _ingest(region, "recording-job-queue"), _ingest(region, "ncore-job-definition")
    s3 = clients("s3", region)
    source = drive_source(s3, lake, drive)
    ext, reasons = current_extraction(s3, restricted, source, drive)
    if reasons:
        raise Refused(
            f"the current extraction {ext} of {drive} cannot be converted: {', '.join(reasons)} "
            "(docs/deploy-and-run.md)"
        )
    # The NCore job fails until the anonymise job has written the blurred videos
    waiting = anonymise_waiting(s3, lake, restricted, source, drive, ext) if anonymises(region) else []
    if waiting:
        raise Refused(
            f"anonymise has not written {L.drive_prefix('anonymised', source, drive)} yet "
            f"({' '.join(waiting)}; the job starts after QC; {CLI} runs jobs --queue anonymise shows it): "
            "run this again when it SUCCEEDED"
        )
    window = f"START_S={start or 0} DURATION_S={duration or NC.WINDOW_S} (seconds after the drive's time base)"
    print(f"drive {drive} (source {source}), extraction {ext}, {window}")
    if dry:
        print(
            f"dry run: would allocate the run ID (scripts/run_catalog.py allocate: register and status records in "
            f"s3://{lake}/catalog/), then submit the NCore job ({jobdef}, queue {queue}); nothing written"
        )
        return 0
    rid = allocate(
        lake,
        region,
        "ncore",
        NCORE_WAIT_MIN,
        {"DRIVE": drive, "INGEST_KEY": L.extracted_record_key(source, drive, ext, "verdict.json")},
    )
    _submit(
        clients("batch", region),
        queue,
        jobdef,
        f"ncore-{drive}",
        {
            "RUN_ID": rid,
            "NCORE_SOURCE": source,
            "NCORE_DRIVE": drive,
            "NCORE_EXTRACT_RUN": ext,
            "NCORE_START_S": start,
            "NCORE_DURATION_S": duration,
        },
    )
    print(f"submitted the NCore job of {drive} ({jobdef})")
    print(f"RUN_ID={rid}")
    print(f"output: s3://{restricted}/{L.drive_prefix('ncore', source, drive, rid)} (checks/checks.json last)")
    print(
        f"next: {CLI} data status --run {rid}; on PASS {CLI} data ncore-export --drive {drive} --run {rid} "
        "--allow-unredacted"
    )
    return 0


def cmd_export(env, clients) -> int:
    drive, run = env.get("DRIVE", ""), env.get("RUN", "") or None
    dest_region, region, dry = (
        env.get("REGION", ""),
        env.get("SRC_REGION") or env.get("REGION", ""),
        env.get("DRY_RUN") == "1",
    )
    if env.get("ALLOW_UNREDACTED") != "1":
        raise Refused(
            "an NCore run holds unredacted frames, poses and places: name --allow-unredacted to copy it into "
            "the artifacts bucket"
        )
    if not L.DRIVE_ID_RE.fullmatch(drive) or run is not None and not L.RUN_ID_RE.fullmatch(run):
        raise Refused(f"DRIVE={drive[:80]!r} RUN={str(run)[:80]!r}: a drive ID and an NCore run ID")
    lake, restricted = contract("datalake", "bucket", region), contract("datalake", "restricted-bucket", region)
    if not (lake and restricted):
        raise Refused(lake_missing(region))
    dest = contract("artifacts", "bucket", dest_region)
    if not dest:
        raise Refused(f"no artifacts bucket in {dest_region or 'this region'}: deploy PhysicalAiAutoArtifacts")
    queue, jobdef = _ingest(region, "recording-job-queue"), _ingest(region, "ncore-export-job-definition")
    s3 = clients("s3", region)
    source = drive_source(s3, lake, drive)
    rid, doc, files = ncore_run(s3, restricted, source, drive, run)
    prefix = L.drive_prefix("ncore", source, drive, rid)
    values = NC.launch_values(doc, f"s3://{dest}/{prefix}sequence/")
    print(f"NCore run {rid} of {drive}: {len(files)} files, s3://{restricted}/{prefix} -> s3://{dest}/{prefix}")
    if get_json(clients("s3", dest_region), dest, prefix + "checks/checks.json") is not None:
        print("the copy is there already (its checks.json): nothing to copy")
        print("\n".join(values))
        return 0
    if dry:
        for f in files:
            print(f"would copy: {f}")
        print(
            f"dry run: would allocate the run ID, then submit the export job ({jobdef}, queue {queue}); nothing written"
        )
        return 0
    xid = allocate(
        lake,
        region,
        "ncore-export",
        EXPORT_WAIT_MIN,
        {"DRIVE": drive, "INGEST_KEY": L.ncore_checks_key(source, drive, rid)},
    )
    _submit(
        clients("batch", region),
        queue,
        jobdef,
        f"ncore-export-{drive}",
        {"RUN_ID": xid, "NCORE_SOURCE": source, "NCORE_DRIVE": drive, "NCORE_RUN": rid, "DEST_REGION": dest_region},
    )
    print(f"submitted the export job of {rid} ({jobdef})")
    print(f"RUN_ID={xid}")
    print(f"follow: {CLI} runs watch --lake ncore-export/{xid}")
    print("when it ends (checks.json last), launch nurec / launch autolabel take:")
    print("\n".join(values))
    return 0


def cmd_samples(env, clients) -> int:
    drive, run, name, t0 = env.get("DRIVE", ""), env.get("RUN", ""), env.get("NAME", ""), env.get("T0", "")
    region, dry = env.get("SRC_REGION") or env.get("REGION", ""), env.get("DRY_RUN") == "1"
    if env.get("ALLOW_UNREDACTED") != "1":
        raise Refused(
            "an NCore run holds unredacted frames, poses and places: name --allow-unredacted to make a "
            "sample set from it in the artifacts bucket"
        )
    sequence = env.get("SEQUENCE_S3", "")
    if sequence and (drive or run):
        raise Refused("--sequence-s3 takes the place of --drive and --run: name one of the two")
    if not (sequence or L.DRIVE_ID_RE.fullmatch(drive) and L.RUN_ID_RE.fullmatch(run)) or not SM.S.NAME.fullmatch(name):
        raise Refused(
            f"DRIVE={drive[:80]!r} RUN={run[:80]!r} NAME={name[:80]!r}: a drive ID and an NCore run ID (or "
            "--sequence-s3) and a set name of 1-64 [A-Za-z0-9_-]"
        )
    fmt = env.get("FORMAT") or "bench"
    if fmt not in ("bench", "recipe", "labelling"):
        raise Refused(
            f"FORMAT={fmt[:20]!r}: bench (a bench sample set), recipe (the SFT recipe's driving data) or labelling "
            "(a labelling package)"
        )
    if fmt in ("recipe", "labelling") and (t0 or not sequence):
        raise Refused(
            f"{'labels export' if fmt == 'labelling' else '--format recipe'} takes the whole sequence of --sequence-s3 "
            "(a sequence folder of the artifacts bucket): no --t0, no --drive --run"
        )
    frames = env.get("FRAMES") or str(SM.PK.FRAMES_DEFAULT)
    if fmt == "labelling" and not (frames.isdigit() and 1 <= int(frames) <= SM.PK.FRAMES_MAX):
        raise Refused(f"FRAMES={frames[:20]!r}: 1 to {SM.PK.FRAMES_MAX} lidar frames")
    try:
        t0s = [] if fmt in ("recipe", "labelling") else SM.parse_t0s(t0)
    except ValueError as e:
        raise Refused(f"T0={e}") from None
    front = env.get("FRONT_CAMERA", "")
    if not SM.front_camera_ok(front):
        raise Refused(
            f"FRONT_CAMERA={front[:80]!r}: a camera ID of 1-64 [a-z0-9_] that is not the camera of another slot "
            "of the profile (that camera keeps its own slot)"
        )
    queue, jobdef = _ingest(region, "recording-job-queue"), _ingest(region, "ncore-samples-job-definition")
    if sequence:
        p = _sequence_plan(env, clients, sequence, name, t0s, front or None, fmt, env.get("NO_CAMERAS") == "1")
    else:
        p = _run_plan(env, clients, drive, run, name, t0s, front or None)
    if fmt == "labelling":
        print(
            f"package  {frames} lidar frames of {p['lidar']} spread evenly over the sequence{p['note']}, as binary PCD "
            f"in the rig frame; cameras: {', '.join(p['real']) or 'none (--no-cameras)'}"
        )
        print(
            "private  batch.json beside package/ (the sequence, its absolute times and rig poses): pai labels import "
            "reads it; never send it to a labelling tool"
        )
    elif fmt == "recipe":
        print(
            f"recipe   the whole sequence{p['note']} in the layout of the SFT recipe's TartanDriveDataset: the "
            f"{p['real'][0]} camera's JPEGs as image_left_color.tar, the rig poses at "
            f"{1e6 / SM.RECIPE_POSE_STEP_US:g} Hz as super_odom/, with their Unix times (the recipe's split audit)"
        )
    else:
        print(
            f"samples  {len(t0s)} at t0 = {', '.join(f'{t / 1e6:g}' for t in t0s)} s; poses cover each "
            f"t0-{SM.BEFORE_US / 1e6:g} s..t0+{SM.AFTER_US / 1e6:g} s at 10 Hz{p['note']}"
        )
        print(f"cameras  {', '.join(p['real'])}; uniform fill: {len(SM.S.NAMES) - len(p['real'])}")
    print(f"output   s3://{p['dest']}/{p['out']}")
    last = {"recipe": SM.RECIPE_JSON, "labelling": SM.PK.BATCH_JSON}.get(fmt, SM.S.MANIFEST)
    when = {"recipe": "train on it", "labelling": "download the package"}.get(fmt, "copy the set into datasets/")
    if get_json(clients("s3", env.get("REGION", "")), p["dest"], p["out"] + last) is not None:
        print(f"a set named {name} is there already (its {last}): nothing to make; another --name makes another set")
        print(f"next: {p['later']}")
        return 0
    if dry:
        print(
            f"dry run: would allocate the run ID, then submit the samples job ({jobdef}, queue {queue}); nothing "
            "written"
        )
        print(f"when the job ends ({last} last), {when}:")
        print(f"next: {p['later']}")
        return 0
    command = "labels export" if fmt == "labelling" else "data samples"
    xid = allocate(p["lake"], region, "ncore-export", EXPORT_WAIT_MIN, p["params"], command=command)
    _submit(
        clients("batch", region),
        queue,
        jobdef,
        f"ncore-export-samples-{p['drive'] or 'sequence'}",
        {
            "RUN_ID": xid,
            **p["values"],
            "SAMPLES_FRONT_CAMERA": front,
            "DEST_REGION": env.get("REGION", ""),
            "SAMPLES_NAME": name,
            "SAMPLES_T0_US": ",".join(str(t) for t in t0s),
            **({"SAMPLES_FORMAT": fmt} if fmt != "bench" else {}),
            **(
                {"SAMPLES_FRAMES": frames, "SAMPLES_CAMERAS": "0" if env.get("NO_CAMERAS") == "1" else "1"}
                if fmt == "labelling"
                else {}
            ),
        },
    )
    print(f"submitted the {'labelling' if fmt == 'labelling' else 'samples'} job of {p['what']} ({jobdef})")
    print(f"RUN_ID={xid}")
    print(f"follow: {CLI} runs watch --lake ncore-export/{xid}")
    print(f"when the job ends ({last} last), {when}:")
    print(f"next: {p['later']}")
    return 0


def _cameras(cams: list[str], front: str | None, what: str) -> list[str]:
    """The sequence's cameras of the profile's slots; Refused without the front wide slot's camera."""
    ids = SM.camera_ids(front)
    if ids[SM.S.FRONT_WIDE] not in cams:
        raise Refused(
            f"{what} has no {ids[SM.S.FRONT_WIDE]}: a bench sample needs the frames of the front wide slot (its "
            f"cameras: {', '.join(cams) or 'none'}; --front-camera names another camera for it)"
        )
    return [ids[n] if ids[n] == n.lower() else f"{ids[n]} (as {n.lower()})" for n in SM.S.NAMES if ids[n] in cams]


def _run_plan(env, clients, drive: str, run: str, name: str, t0s: list[int], front: str | None) -> dict:
    """The cmd_samples plan of --drive --run: the PASS NCore run, its pose span, cameras and the set's key."""
    region = env.get("SRC_REGION") or env.get("REGION", "")
    lake, restricted = contract("datalake", "bucket", region), contract("datalake", "restricted-bucket", region)
    if not (lake and restricted):
        raise Refused(lake_missing(region))
    dest = contract("artifacts", "bucket", env.get("REGION", ""))
    if not dest:
        raise Refused(f"no artifacts bucket in {env.get('REGION') or 'this region'}: deploy PhysicalAiAutoArtifacts")
    s3 = clients("s3", region)
    source = drive_source(s3, lake, drive)
    if SRC.confidential_source(drive) or SRC.confidential_source(source):
        raise Refused(f"{drive}: {CONFIDENTIAL}")
    rid, doc, _ = ncore_run(s3, restricted, source, drive, run)
    span = ((doc.get("window") if isinstance(doc.get("window"), dict) else {}) or {}).get("poses_s")
    if not isinstance(span, (int, float)) or isinstance(span, bool):
        raise Refused(
            f"{rid}: checks.json has no pose span (window.poses_s): convert the window again with "
            f"{CLI} data ncore --drive {drive}"
        )
    errors = SM.window_errors(t0s, int(round(span * 1_000_000)))
    if errors:
        raise Refused(f"NCore run {rid} has {span:g} s of poses: " + "; ".join(errors))
    real = _cameras(NC.sensor_ids(doc["sequence_meta"], "cameras"), front, f"NCore run {rid}")
    print(f"source   ncore/{rid} of drive {drive} (checks PASS)")
    return {
        "lake": lake,
        "dest": dest,
        "drive": drive,
        "out": L.ncore_samples_prefix(source, drive, rid, name),
        "real": real,
        "note": "",
        "later": f"{CLI} data sync-samples --drive {drive} --run {rid} --name {name}",
        "params": {"DRIVE": drive, "INGEST_KEY": L.ncore_checks_key(source, drive, rid)},
        "values": {"NCORE_SOURCE": source, "NCORE_DRIVE": drive, "NCORE_RUN": rid},
        "what": rid,
    }


def sequence_listing(s3, bucket: str, folder: str) -> tuple[str, dict]:
    """(the folder's one meta .json, {file: size} of the files directly in it)."""
    files, kw = {}, {"Bucket": bucket, "Prefix": folder, "Delimiter": "/"}
    while True:
        r = s3.list_objects_v2(**kw)
        for o in r.get("Contents") or ():
            files[o["Key"][len(folder) :]] = int(o.get("Size") or 0)
        if not r.get("IsTruncated"):
            break
        kw["ContinuationToken"] = r["NextContinuationToken"]
    metas = sorted(n for n in files if n.endswith(".json"))
    if len(metas) != 1:
        raise Refused(
            f"s3://{bucket}/{folder}: an NCore sequence folder holds exactly one meta .json, found "
            f"{', '.join(metas[:5]) or 'none'}"
        )
    return metas[0], files


def _sequence_plan(
    env, clients, uri: str, name: str, t0s: list[int], front: str | None, fmt: str = "bench", no_cameras: bool = False
) -> dict:
    """The cmd_samples plan of --sequence-s3: the folder's checks, stores, pose span, cameras and the set's key."""
    dest_region, region = env.get("REGION", ""), env.get("SRC_REGION") or env.get("REGION", "")
    lake = contract("datalake", "bucket", region)
    if not lake:
        raise Refused(lake_missing(region))
    dest = contract("artifacts", "bucket", dest_region)
    if not dest:
        raise Refused(f"no artifacts bucket in {dest_region or 'this region'}: deploy PhysicalAiAutoArtifacts")
    m = S3_FOLDER.fullmatch(uri)
    got = L.sequence_folder(m.group(2)) if m and m.group(1) == dest else None
    if got is None:
        raise Refused(
            f"SEQUENCE_S3={uri[:200]!r}: a sequence folder of s3://{dest}/ (the artifacts bucket of "
            f"{dest_region or 'this region'}): ncore/source=<source>/drive_id=<drive>/run_id=<run>/sequence/ or "
            "datasets/<folder>/"
        )
    key, drive = m.group(2), got.get("drive_id")
    if SRC.confidential_source(key):
        raise Refused(f"{key}: {CONFIDENTIAL}")
    gpu, s3 = clients("s3", dest_region), clients("s3", region)
    parent, licence, tied, doc = "", None, False, None
    if drive:
        rec = drive_record(s3, lake, drive)
        if rec["source"] != got["source"]:
            raise Refused(f"{drive}: its drive record names the source {rec['source']}, not {got['source']}")
        if SRC.confidential_source(rec["source"]):
            raise Refused(f"{drive}: {CONFIDENTIAL}")
        doc = get_json(gpu, dest, L.ncore_checks_key(got["source"], drive, got["run_id"]))
        if doc is None or doc.get("drive") != drive or doc.get("source", got["source"]) != got["source"]:
            raise Refused(f"{key}: no checks.json of drive {drive} and run {got['run_id']} beside it")
        if doc.get("verdict") != "PASS":
            raise Refused(f"{got['run_id']}: its checks.json is {doc.get('verdict')}: only a PASS sequence makes a set")
        # The sequence's writer (run.json's parent): the stage whose status record holds the run ID
        stage = next(
            (s for s in SM.PARENT_STAGES if get_json(s3, lake, L.status_key(s, got["run_id"])) is not None), None
        )
        if stage is None:
            raise Refused(
                f"{got['run_id']}: no status record of a run of {' or '.join(SM.PARENT_STAGES)} (the writer of the "
                "sequence)"
            )
        parent = f"{stage}/{got['run_id']}"
        # Only an ncore-export copy names sequence_sha256, which ties the stores to the PASS
        tied = isinstance(doc.get("sequence_sha256"), str)
        licence = rec.get("licence") if isinstance(rec.get("licence"), dict) else None
    meta_name, files = sequence_listing(gpu, dest, key)
    if tied and NC.SEQUENCE_SHA256 not in files:  # the job reads it first and stops without it
        raise Refused(f"{key}: no {NC.SEQUENCE_SHA256}, to which its checks.json's sequence_sha256 ties the stores")
    body = gpu.get_object(Bucket=dest, Key=key + meta_name)["Body"].read(META_MAX + 1)
    try:
        meta = json.loads(body) if len(body) <= META_MAX else None
    except ValueError:
        meta = None
    stores, cams, span, errors = SM.sequence_stores(meta, front)
    lidars: list[str] = []
    if fmt == "labelling":
        stores, cams, lidars, errors = SM.labelling_stores(meta, not no_cameras)
        # Labellers see the camera frames: only anonymised frames go
        anonymised = isinstance(doc, dict) and doc.get("camera_source") == "anonymised"
        if cams and not no_cameras and not anonymised:
            raise Refused(
                f"{key}: no checks.json beside it says that its camera frames are anonymised (camera_source "
                f"{(doc or {}).get('camera_source', 'none')!r}): add --no-cameras to send the lidar frames only, or "
                "convert the drive again with [stages.anonymise] enabled = true"
            )
    # The job refuses this too, but only after its start
    sid = str(meta.get("sequence_id") or "") if isinstance(meta, dict) else ""
    if any(SRC.confidential_source(x) for x in (sid, meta_name, *stores)):
        raise Refused(f"{meta_name}: {CONFIDENTIAL}")
    errors += [f"missing:{s}" for s in stores if s not in files]
    if errors:
        raise Refused(f"{meta_name}: not an NCore sequence meta of the store files here ({', '.join(errors[:5])})")
    if span is None:
        raise Refused(f"{meta_name}: no sequence_timestamp_interval_us, so no pose span to check each t0 against")
    errors = SM.window_errors(t0s, span)
    if errors:
        raise Refused(f"the sequence has {span / 1e6:g} s of poses: " + "; ".join(errors))
    real = [] if fmt == "labelling" else _cameras(cams, front, meta_name)
    if fmt == "labelling":
        real = [] if no_cameras else cams
    elif fmt == "recipe":
        real = [SM.camera_ids(front)[SM.S.FRONT_WIDE]]  # the recipe reads the front wide camera only
    where = (
        f"drive {drive}, {parent}, checks PASS; "
        + ("each store against sequence.sha256" if tied else "no sequence_sha256 there: each store's sha256 recorded")
        if drive
        else "a folder of datasets/: no drive, no checks.json; each store's sha256 recorded"
    )
    print(f"source   {uri} ({where})")
    if licence:
        print(f"licence  {licence.get('licence_record')} ({licence.get('licence_id')}): the set keeps its terms")
    size = sum(files[s] for s in stores)
    print(f"reads    {len(stores)} store files of {meta_name}, {size / 1e9:.2f} GB: {', '.join(stores)}")
    return {
        "lake": lake,
        "dest": dest,
        "drive": drive,
        "out": {"recipe": L.sequence_recipe_prefix, "labelling": L.sequence_labelling_prefix}.get(
            fmt, L.sequence_samples_prefix
        )(key, name),
        "lidar": ", ".join(lidars),
        "real": real,
        "note": f" (the sequence: {span / 1e6:g} s)",
        "later": (
            f"the SFT recipe reads s3://{dest}/{L.sequence_recipe_prefix(key, name)} (recipe.json: the recording "
            "and its time span for the split manifest)"
            if fmt == "recipe"
            else f"{CLI} labels download --sequence-s3 {uri} --name {name}"
            if fmt == "labelling"
            else f"{CLI} data sync-samples --sequence-s3 {uri} --name {name}"
        ),
        "params": {"DATASET_S3": f"s3://{dest}/{key}", **({"DRIVE": drive} if drive else {})},
        "values": {"SAMPLES_SEQUENCE": key, "SAMPLES_STORES": ",".join(stores), "SAMPLES_PARENT": parent},
        "what": key,
    }


def _boto3_clients():
    import boto3

    made = {}

    def client(service: str, region: str):
        if (service, region) not in made:
            made[(service, region)] = boto3.client(service, **({"region_name": region} if region else {}))
        return made[(service, region)]

    return client


def main(argv=None, environ=None, clients=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    cmd = {"ncore": cmd_ncore, "export": cmd_export, "samples": cmd_samples}.get(argv[0] if len(argv) == 1 else "")
    if cmd is None:
        print("usage: data_ncore.py ncore | export | samples (the env of the module doc)", file=sys.stderr)
        return 2
    try:
        return cmd(environ, clients or _boto3_clients())
    except (Refused, RC.Refused) as e:
        print(f"ERROR: {e} (nothing was started)", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        print(
            f"ERROR: {_code(e) or type(e).__name__}: {str(e)[:300]} (nothing was started, or see above)",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
