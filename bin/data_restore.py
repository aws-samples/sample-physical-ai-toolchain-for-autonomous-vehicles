#!/usr/bin/env python3
"""data_restore.py — the CLI's data restore: the archived payloads of one drive (scripts/restore.py)

  DRIVE=<drive id> [DAYS=<days the copy stays, 1-30, default 7>] [REGION=<GPU region>] \\
      [SRC_REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/data_restore.py

RestoreObject (Tier Standard, the operator's credentials) on each object of 128 KB or more. DRY_RUN=1 only reads.
Exit codes: 0 done, 1 an AWS call failed (run it again: a running restore is not started twice), 2 refused.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RS = _load("pai_restore", "scripts/restore.py")
RC, L = RS.RC, RS.L
DEFAULT_DAYS = 7


def contract(component: str, key: str, region: str) -> str:
    """An SSM contract value (bin/lib/contract.sh) in region, '' when unreadable."""
    import subprocess

    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def main(environ=None, store_factory=None, logs=None) -> int:
    environ = os.environ if environ is None else environ
    drive, lake_region = environ.get("DRIVE", ""), environ.get("SRC_REGION") or environ.get("REGION", "")
    try:
        if not L.DRIVE_ID_RE.fullmatch(drive):
            raise RC.Refused(f"DRIVE={drive[:80]!r}: a drive ID")
        try:
            days = int(environ.get("DAYS") or DEFAULT_DAYS)
        except ValueError:
            days = 0
        if not 1 <= days <= RS.DAYS_MAX:
            raise RC.Refused(f"DAYS={environ.get('DAYS')!r}: a whole number of days from 1 to {RS.DAYS_MAX}")
        make = store_factory or RS.Store
        bucket = contract("datalake", "bucket", lake_region)
        restricted = contract("datalake", "restricted-bucket", lake_region)
        if not (bucket and restricted):
            raise RC.Refused(
                "the data lake buckets (SSM /pai-auto/datalake/bucket, restricted-bucket) could not be "
                f"read in {lake_region or 'the default region'}: PhysicalAiAutoDataLake is not deployed "
                "there, or AWS was not reached (the warning above)"
            )
        rs = RS.Restore(
            drive, make(restricted, lake_region), make(bucket, lake_region), logs or RS.events_client(lake_region)
        )
        if environ.get("DRY_RUN") == "1":
            print("\n".join(rs.plan_lines(rs.plan(), days)))
            print("dry run: nothing was changed")
            return 0
        print(f"restored {drive}: {rs.run(days)}")
        return 0
    except RC.Refused as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        print(
            f"ERROR: {e.__class__.__name__}: {str(e)[:300]} (run it again: a restore that runs is not started twice)",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
