#!/usr/bin/env python3
"""The CLI's data catalog import: the catalogue records of one file into catalog/ of the data lake.

  FILE=<records.yaml|.yml|.json> [REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/catalog_import.py

scripts/drive_catalog.py plan() checks every record first, and any refusal writes nothing. A token like a VIN refuses
an ID and only warns in other text. The operator's credentials write the records (no role writes them). A record that
is there with equal content is done, so the same file can run again (docs/design/multi-sensor-ingest.md).
Exit codes: 0 done (or the plan passed), 1 an AWS read or write failed, 2 the file or a record is refused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import runpy
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# By path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
SAY = {"create": "create", "there": "there (equal content)", "close": "close (sets end)"}


def _catalog():
    spec = importlib.util.spec_from_file_location("pai_drive_catalog", ROOT / "scripts/drive_catalog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BadFile(ValueError):
    """FILE cannot be read as a file of records."""


def load(path: str, limit: int) -> object:
    """The records of FILE: a regular file of at most `limit` bytes, opened without following a link."""
    if not path or not os.path.isabs(path):
        raise BadFile("FILE: the absolute path of a .yaml, .yml or .json file")
    if not path.endswith((".yaml", ".yml", ".json")):
        raise BadFile("FILE: a .yaml, .yml or .json file")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as e:
        raise BadFile(f"FILE: cannot open it without following a link ({e.strerror})") from e
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise BadFile("FILE: not a regular file")
        data = f.read(limit + 1)
    if len(data) > limit:
        raise BadFile(f"FILE: more than {limit} bytes")
    try:
        text = data.decode("utf-8")
        if path.endswith(".json"):
            return json.loads(text)
        try:
            import yaml
        except ImportError:
            raise BadFile(
                "FILE: a YAML file needs PyYAML (pip install -r requirements-dev.txt); or give it as .json"
            ) from None
        return yaml.safe_load(text)
    except BadFile:
        raise
    except Exception as e:  # noqa: BLE001 (UnicodeDecodeError, JSONDecodeError, yaml.YAMLError)
        raise BadFile(f"FILE: not {'JSON' if path.endswith('.json') else 'YAML'} ({type(e).__name__})") from None


def lake_bucket(region: str) -> str:
    """The contract's data lake bucket, '' when it cannot be read (contract.sh prints the AWS error)."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", "datalake", "bucket"],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def main(environ=None, store=None) -> int:
    """store: the catalogue's store (tests give a fake), else the contract's data lake bucket."""
    environ = os.environ if environ is None else environ
    dc = _catalog()
    dry, region = environ.get("DRY_RUN") == "1", environ.get("REGION", "")
    try:
        doc = load(environ.get("FILE", ""), dc.FILE_MAX_BYTES)
    except BadFile as e:
        print(f"ERROR: {e} (nothing was written)", file=sys.stderr)
        return 2
    if store is None:
        bucket = lake_bucket(region)
        if not bucket:
            print(
                f"ERROR: the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in "
                f"{region or 'the default region'}: PhysicalAiAutoDataLake is not deployed there, or AWS was not "
                "reached (the warning above)",
                file=sys.stderr,
            )
            return 1
        store = dc.Store(bucket, region)
    print(f"catalogue: s3://{store.bucket}/catalog/ (written with your credentials: no role writes these records)")
    try:
        steps, errors = dc.plan(store, doc)
    except dc.RC.CatalogError as e:
        print(f"ERROR: the catalogue could not be read: {e} (nothing was written)", file=sys.stderr)
        return 1
    for line in dc.warnings(doc):
        print(f"warning: {line} (written anyway)", file=sys.stderr)
    for line in errors:
        print(f"refused: {line}", file=sys.stderr)
    if errors:
        print(
            'ERROR: the file is refused (nothing was written); docs/design/multi-sensor-ingest.md "Catalogue records"',
            file=sys.stderr,
        )
        return 2
    if not steps:
        print("the file holds no records")
    for s in steps:
        print(f"{'would ' if dry and s.action != 'there' else ''}{SAY[s.action]}: {s.key}")
    if dry:
        return 0

    def done(s) -> None:
        if s.action != "there":
            print(f"done: {s.key}")

    try:
        dc.apply(store, steps, done=done)
    except dc.RC.Refused as e:
        print(
            f"ERROR: {e} (the records before it were written; fix the file and run the import again)", file=sys.stderr
        )
        return 2
    except dc.RC.CatalogError as e:
        print(f"ERROR: {e} (the records before it were written; run the import again)", file=sys.stderr)
        return 1
    print(f"next: {CLI} data catalog list")
    return 0


if __name__ == "__main__":
    sys.exit(main())
