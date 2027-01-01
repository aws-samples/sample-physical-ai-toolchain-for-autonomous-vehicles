#!/usr/bin/env python3
"""scenes.py: the operator-data check of `pai launch nurec-serve` (docs/design/byo-models.md D1, D15).

The render service sends frames to a client outside the account's buckets and the desktop, so it takes only scenes of
operator data. For each NuRec run, this check walks the runs that its data came from (scripts/lineage/sources.py
ancestors and reason, the one rule of what PhysicalAI-AV data is) over the run.json files of the artifacts bucket,
and refuses the run when the walk finds PhysicalAI-AV data, cannot read a record or names no input at all (fail
closed). The register of the data lake is not read: its Region can be another one, and the instance role of the service
does not read it.

  python3 -I scenes.py check --bucket <artifacts-bucket> [--region <region>] <nurec run ID>…

One line per run: `operator data: nurec/<run-id>` or `refused: nurec/<run-id>: <reason>`. Exit 0 when every run is
operator data, 1 when one is refused, 2 for a bad argument (not a run ID, a run named twice). bin/pipeline-run.sh runs
it for the plan and the start (the operator's credentials), and scripts/run_nurec_serve.sh again on the instance before
the renderer starts (AlpaSimInstanceRole reads runs/*). Standard library only; reads only (aws s3 cp <uri> -).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, *paths: Path):
    """A module by path (the first that exists): the deployed copy next to this folder, else the checkout's."""
    for p in paths:
        if p.is_file():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{name}: none of {[str(p) for p in paths]}")


layout = _load("_pai_serve_layout", HERE.parent / "layout.py", HERE.parent.parent / "stacks" / "layout.py")
SRC = _load("_pai_serve_sources", HERE.parent / "lineage" / "sources.py")

_S3_MISSING = re.compile(r"An error occurred \((?:404|NoSuchKey|NotFound)\)")


def fetch_json(uri: str, region: str | None):
    """The JSON of `aws s3 cp <uri> -`: None when there is no such key, {"_unreadable": True} when it is not JSON. Any
    other failure raises OSError, so the walk fails closed."""
    try:
        p = subprocess.run(
            ["aws", "s3", "cp", uri, "-", *(["--region", region] if region else [])],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise OSError(f"aws s3 cp {uri}: {e}") from None
    if p.returncode:
        if _S3_MISSING.search(p.stderr or ""):
            return None
        raise OSError(f"aws s3 cp {uri}: {(p.stderr or '').strip()[-300:] or f'exit {p.returncode}'}")
    try:
        return json.loads(p.stdout)
    except ValueError:
        return {"_unreadable": True}


def walk_read(bucket: str, region: str | None, fetch=fetch_json):
    """read(stage, run_id) of sources.ancestors over the artifacts bucket: (None, the run's run.json). None for a run
    of the restricted bucket or the data lake: the key that led to it names its source. Each run.json is read once."""
    seen: dict = {}

    def read(stage: str, run_id: str):
        if layout.stage_bucket(stage) in ("restricted", "datalake"):
            return None
        if (stage, run_id) not in seen:
            key = layout.run_prefix(stage, run_id, "artifacts") + "run.json"  # ValueError: no run folder, fail closed
            seen[(stage, run_id)] = fetch(f"s3://{bucket}/{key}", region)
        return None, seen[(stage, run_id)]

    return read


def refusal(run_id: str, read) -> str | None:
    """Why the scene of a NuRec run is not operator data (sources.reason of its walk, fail closed), or None."""
    if not isinstance(run_id, str) or not layout.RUN_ID_RE.fullmatch(run_id):
        return "not a run ID (a lower-case ULID)"
    nodes = SRC.ancestors("nurec", run_id, read)
    why = SRC.reason(nodes)
    if why is None and not any(n["inputs"] or n["sources"] or n["drive_ids"] for n in nodes):
        # A record that names no data says nothing of its source, and the frames leave the account
        return f"nurec/{run_id}: its records name no input"
    return why


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="exit 1 when a NuRec run's scene is not operator data")
    c.add_argument("--bucket", required=True, help="the artifacts bucket")
    c.add_argument("--region")
    c.add_argument("runs", nargs="+", metavar="RUN_ID")
    a = ap.parse_args(argv)
    if len(set(a.runs)) != len(a.runs):
        print("ERROR: a nurec run is named twice", file=sys.stderr)
        return 2
    bad_ids = [r for r in a.runs if not layout.RUN_ID_RE.fullmatch(r)]
    if bad_ids:
        print(f"ERROR: not a nurec run ID (a lower-case ULID): {', '.join(bad_ids)}", file=sys.stderr)
        return 2
    read, bad = walk_read(a.bucket, a.region), 0
    for rid in a.runs:
        why = refusal(rid, read)
        if why:
            bad += 1
            # a run and an input, no result value
            print(f"refused: nurec/{rid}: {why} (the render service takes operator data only)")
        else:
            print(f"operator data: nurec/{rid}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
