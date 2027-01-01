#!/usr/bin/env python3
"""upload_samples.py — upload an operator sample set for the Alpamayo 2 Edge bench (data upload-samples), or copy a
set that data samples staged from an NCore window into datasets/ (data sync-samples)
(docs/design/alpamayo2-edge.md D10).

  DIR=<set folder> NAME=<name> [REGION=<GPU region>] [DRY_RUN=1] python3 -I bin/upload_samples.py
  DRIVE=<drive> RUN=<NCore run> NAME=<name> [REGION=<GPU region>] [SRC_REGION=<data-lake region>] [DRY_RUN=1] \\
      python3 -I bin/upload_samples.py sync
  SEQUENCE_S3=s3://<artifacts-bucket>/<folder>/ NAME=<name> [REGION=<GPU region>] [SRC_REGION=<data-lake region>] \\
      [DRY_RUN=1] python3 -I bin/upload_samples.py sync

The bench's checks run before any AWS call. The set goes to datasets/alpamayo2edge/samples/<NAME>/<manifest sha256>/
with the operator's credentials (no role writes datasets/). manifest.json goes last: a manifest at the key means a
complete set. DRY_RUN=1 writes nothing. sync copies from the artifacts bucket, never the restricted one (its payload
deny holds for the operator too). The staged manifest's source must name DRIVE and RUN, or the datasets/ folder of
SEQUENCE_S3.
Exit codes: 0 done (or the plan passed), 1 an AWS step failed, 2 the set or an argument is refused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import runpy
import concurrent.futures
import hashlib
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# By path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _samples():
    return _load("a2e_samples", "scripts/alpamayo2edge/samples.py")


# Each object of a set gets the PII tag: the frames can show people or plates, and the manifest expires with them.
# Without it no retention rule of datasets/ matches (stacks/layout.py PII_PREFIXES).
_L = _load("_pai_layout_samples", "stacks/layout.py")
# The one rule of what PhysicalAI-AV data is: data samples refuses it, and so does the copy
_SRC = _load("_pai_sources_samples", "scripts/lineage/sources.py")
TAGGING = f"{_L.PII_TAG}={_L.PII_CLASSES[0]}"
# SEQUENCE_S3 of sync
S3_FOLDER = re.compile(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(.+/)")


# Uploads at a time (a set: at most 50 x 23 files of MAX_FRAME_BYTES)
WORKERS = 8


class Changed(RuntimeError):
    """A file that is not the one that the check hashed."""


def _read(root: Path, sid: str, rel: str, want: str, limit: int) -> bytes:
    """One manifest file, read once: no link in its path, a regular file of at most limit bytes, the manifest's
    sha256. Else Changed."""
    path = root / sid / rel
    if os.path.realpath(path) != os.path.join(os.path.realpath(root), sid, *rel.split("/")):
        raise Changed(f"{sid}/{rel}: a symbolic link in its path")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as e:
        raise Changed(f"{sid}/{rel}: cannot open it without following a link ({e.strerror})") from e
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise Changed(f"{sid}/{rel}: not a regular file of at most {limit} bytes")
        data = f.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != want:
        raise Changed(f"{sid}/{rel}: it changed since the check (its sha256 is not the manifest's)")
    return data


def _put(env: dict, data: bytes, bucket: str, key: str, tmp: str, *extra: str) -> None:
    """Put the checked bytes with TAGGING and a SHA256 checksum that S3 checks.

    aws s3 cp has no --tagging, so put-object sends a file of the private folder tmp."""
    fd, path = tempfile.mkstemp(dir=tmp)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        args = (
            "s3api",
            "put-object",
            "--bucket",
            bucket,
            "--key",
            key,
            "--body",
            path,
            *extra,
            "--tagging",
            TAGGING,
            "--checksum-algorithm",
            "SHA256",
        )
        print("+ aws " + shlex.join(args), flush=True)
        subprocess.run(["aws", *args], env=env, check=True, stdout=subprocess.DEVNULL)
    finally:
        os.unlink(path)


def _upload(env: dict, lib, root: Path, entries: list, manifest: bytes, bucket: str, key: str, tmp: str) -> int:
    """Every file, then the manifest last. 0, or the exit code after the error."""
    dest = f"s3://{bucket}/{key}"

    def one(sid: str, rel: str, want: str) -> None:
        limit = lib.MAX_SAMPLE_JSON if rel == lib.SAMPLE_JSON else lib.MAX_FRAME_BYTES
        _put(env, _read(root, sid, rel, want, limit), bucket, f"{key}{sid}/{rel}", tmp)

    with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
        futures = [ex.submit(one, e["id"], rel, want) for e in entries for rel, want in sorted(e["files"].items())]
        try:
            for f in futures:
                f.result()
        except (Changed, subprocess.CalledProcessError) as e:
            for f in futures:
                f.cancel()
            why = str(e) if isinstance(e, Changed) else f"aws exit {e.returncode}"
            print(
                f"ERROR: {why}: the set is not complete at {dest} (no manifest.json); check the folder and run the "
                "upload again",
                file=sys.stderr,
            )
            return 2 if isinstance(e, Changed) else 1
    try:
        _put(env, manifest, bucket, key + lib.MANIFEST, tmp, "--content-type", "application/json")
    except subprocess.CalledProcessError as e:
        print(f"ERROR: aws exit {e.returncode}: no manifest.json at {dest}; run the upload again", file=sys.stderr)
        return 1
    return 0


def _bucket(component: str, key: str, region: str) -> str:
    """A bucket of the SSM contract (bin/lib/contract.sh) in region, '' when it cannot be read."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, capture_output=True, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def _drive_source(lake: str, drive: str, region: str, tmp: str) -> str:
    """The source of an active drive of the catalogue (catalog/drives/<drive>.json, at most 128 KB), else ''."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    path = os.path.join(tmp, "drive.json")
    got = subprocess.run(
        [
            "aws",
            "s3api",
            "get-object",
            "--bucket",
            lake,
            "--key",
            _L.drive_key(drive),
            "--range",
            f"bytes=0-{_L.READABLE_MAX_BYTES}",
            path,
        ],
        env=env,
        capture_output=True,
    )
    try:
        rec = json.loads(Path(path).read_bytes()) if got.returncode == 0 else None
    except (OSError, ValueError):
        rec = None
    ok = (
        isinstance(rec, dict)
        and rec.get("drive_id") == drive
        and rec.get("status") == "active"
        and isinstance(rec.get("source"), str)
        and _L.SOURCE_RE.fullmatch(rec["source"])
    )
    return rec["source"] if ok else ""


def sync() -> int:
    """data sync-samples (the module doc)."""
    lib = _samples()
    drive, run, name = (os.environ.get(k, "") for k in ("DRIVE", "RUN", "NAME"))
    dry, region = os.environ.get("DRY_RUN") == "1", os.environ.get("REGION", "")
    src_region = os.environ.get("SRC_REGION") or region
    uri = os.environ.get("SEQUENCE_S3", "")
    m = S3_FOLDER.fullmatch(uri) if uri and not (drive or run) else None
    seq = _L.sequence_folder(m.group(2)) if m else None
    if seq and "drive_id" in seq:  # an NCore run's sequence/ names its drive and run
        drive, run = seq["drive_id"], seq["run_id"]
    folder = seq.get("folder") if seq else None  # a folder of datasets/: no drive
    if uri and seq is None or not (folder or _L.DRIVE_ID_RE.fullmatch(drive) and _L.RUN_ID_RE.fullmatch(run)):
        print(
            f"ERROR: DRIVE={drive[:80]!r} RUN={run[:80]!r} SEQUENCE_S3={uri[:200]!r}: a drive ID and an NCore run ID, "
            "or in their place a sequence folder s3://<artifacts-bucket>/ncore/…/run_id=<run>/sequence/ or "
            "s3://<artifacts-bucket>/datasets/<folder>/ (nothing was copied)",
            file=sys.stderr,
        )
        return 2
    if not lib.NAME.fullmatch(name):
        print(f"ERROR: NAME={name[:80]!r}: a set name of 1-64 [A-Za-z0-9_-] (nothing was copied)", file=sys.stderr)
        return 2
    bucket = _bucket("artifacts", "bucket", region)
    lake = "" if folder else _bucket("datalake", "bucket", src_region)
    if not (bucket and (folder or lake)):
        print(
            f"ERROR: no artifacts bucket{' in ' + region if region else ''} or data lake"
            f"{' in ' + src_region if src_region else ''}: deploy PhysicalAiAutoBase and PhysicalAiAutoDataLake",
            file=sys.stderr,
        )
        return 1
    if m and m.group(1) != bucket:
        print(f"ERROR: {uri[:200]}: not a folder of s3://{bucket}/ (nothing was copied)", file=sys.stderr)
        return 2
    # samples.py downloads with the aws CLI of this process's environment
    if region:
        os.environ.update(AWS_REGION=region, AWS_DEFAULT_REGION=region)
    env = dict(os.environ)
    with tempfile.TemporaryDirectory(prefix="pai-sync-samples-") as tmp:
        source = "" if folder else _drive_source(lake, drive, src_region, tmp)
        if not (folder or source) or seq and not folder and seq["source"] != source:
            print(
                f"ERROR: {drive}: no active drive record of its source in the data lake ({CLI} data catalog list "
                "--type drives; nothing was copied)",
                file=sys.stderr,
            )
            return 2
        if any(_SRC.confidential_source(x) for x in (folder, drive, source) if x):
            print(
                "ERROR: PhysicalAI-AV data (scripts/lineage/sources.py): a sample set's outputs are operator data "
                "(nothing was copied)",
                file=sys.stderr,
            )
            return 2
        staged = (
            _L.sequence_samples_prefix(folder, name) if folder else _L.ncore_samples_prefix(source, drive, run, name)
        )
        of = f"the folder {folder}" if folder else f"drive {drive}, NCore run {run}"

        def fetched(where: str, files: bool):
            """The staged manifest (with files: the whole set and the full check), and the manifest's doc."""
            docs, sha = lib.fetch_staged(Path(tmp) / where, bucket, staged, files=files)
            doc = json.loads((Path(tmp) / where / lib.MANIFEST).read_bytes())
            got = doc.get("source") if isinstance(doc.get("source"), dict) else {}
            if folder:
                ours = set(got) == lib.SOURCE_SEQUENCE_KEYS and got["sequence"] == folder
            else:
                ours = got == {"drive": drive, "ncore_run": run}
            if not ours:
                raise lib.BadSet(f"{lib.MANIFEST}: its source is not {of}")
            return docs, sha, doc

        try:
            _, sha, doc = fetched("manifest", False)
            key = lib.prefix(name, sha)
            there = (
                subprocess.run(
                    ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key + lib.MANIFEST],
                    env=env,
                    capture_output=True,
                ).returncode
                == 0
            )
            docs = []
            if not (dry or there):
                docs, again, _ = fetched("set", True)
                if again != sha:  # the manifest that the key names is the one whose files were checked
                    raise lib.BadSet(f"{lib.MANIFEST}: it changed at s3://{bucket}/{staged} during the copy")
        except lib.BadSet as e:
            print(f"ERROR: {e} (nothing was copied)", file=sys.stderr)
            return 2
        except lib.FetchError as e:
            print(
                f"ERROR: {e}: is s3://{bucket}/{staged} complete (data samples writes manifest.json last)? "
                "(nothing was copied)",
                file=sys.stderr,
            )
            return 1
        entries, dest = doc["samples"], f"s3://{bucket}/{key}"
        print(f"source: s3://{bucket}/{staged} ({of}; {len(entries)} sample(s); manifest sha256 {sha})")
        if docs:
            print("\n".join(lib.summary(docs, sha, sum(len(e["files"]) for e in entries))))
        print(f"destination: {dest} ({'there already: nothing to copy' if there else 'not there yet'})")
        print("writes datasets/ with your credentials: no role writes there")
        if not there and dry:
            for e in entries:
                print(
                    f"would copy: {dest}{e['id']}/ ({len(e['files'])} files, after the bench's full check of the "
                    f"downloaded set; tag {TAGGING})"
                )
            print(f"would copy: {dest}{lib.MANIFEST} (sha256 {sha}; tag {TAGGING}), last, after every file passed")
        elif not there:
            root = Path(tmp) / "set"
            code = _upload(env, lib, root, entries, (root / lib.MANIFEST).read_bytes(), bucket, key, tmp)
            if code:
                return code
    print(f"SAMPLES={dest}")
    print(f"next: {CLI} launch alpamayo-bench --alpamayo-version 2edge --alpamayo-args <tag> --samples {dest}")
    return 0


def main() -> int:
    if sys.argv[1:] == ["sync"]:
        return sync()
    if sys.argv[1:]:
        print("usage: upload_samples.py [sync] (the env of the module doc)", file=sys.stderr)
        return 2
    lib = _samples()
    folder, name, dry = os.environ.get("DIR", ""), os.environ.get("NAME", ""), os.environ.get("DRY_RUN") == "1"
    if not lib.NAME.fullmatch(name):
        print(f"ERROR: NAME must be 1-64 of [A-Za-z0-9_-] (got {name[:80]!r})", file=sys.stderr)
        return 2
    try:
        manifest, sha, docs = lib.check_local(folder)
    except lib.BadSet as e:
        print(f"ERROR: {e} (nothing was uploaded)", file=sys.stderr)
        return 2
    files = sum(len(e["files"]) for e in json.loads(manifest)["samples"])
    print("\n".join(lib.summary(docs, sha, files)))
    region = os.environ.get("REGION", "")
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", "artifacts", "bucket"],
        env=env,
        capture_output=True,
        text=True,
    )
    bucket = got.stdout.strip()
    if got.returncode or not bucket:
        print(
            f"ERROR: no artifacts bucket{' in ' + region if region else ''}: deploy PhysicalAiAutoBase", file=sys.stderr
        )
        return 1
    key = lib.prefix(name, sha)
    dest = f"s3://{bucket}/{key}"
    there = (
        subprocess.run(
            ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key + lib.MANIFEST],
            env=env,
            capture_output=True,
        ).returncode
        == 0
    )
    print(f"destination: {dest} ({'there already: nothing to upload' if there else 'not there yet'})")
    print(
        "writes datasets/ with your credentials: no role writes there; the outputs of the bench on this set are "
        "operator data, private (artifacts bucket only)"
    )
    if not there:
        entries = json.loads(manifest)["samples"]
        if dry:
            for e in entries:
                print(
                    f"would upload: {dest}{e['id']}/ ({len(e['files'])} files, each read once and checked against "
                    f"its sha256 in the manifest; tag {TAGGING})"
                )
            print(f"would upload: {dest}{lib.MANIFEST} (sha256 {sha}; tag {TAGGING}), last, after every file passed")
        else:
            with tempfile.TemporaryDirectory(prefix="pai-samples-") as tmp:
                code = _upload(env, lib, Path(folder), entries, manifest, bucket, key, tmp)
            if code:
                return code
    print(f"SAMPLES={dest}")
    print(f"next: {CLI} launch alpamayo-bench --alpamayo-version 2edge --alpamayo-args <tag> --samples {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
