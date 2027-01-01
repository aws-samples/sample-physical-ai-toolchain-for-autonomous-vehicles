#!/usr/bin/env python3
"""ncore_export.py: the job of `data ncore-export`: one PASS NCore run of the restricted bucket -> the same keys in
the artifacts bucket of one GPU Region (docs/design/multi-sensor-ingest.md D11)

  python3 ncore_export.py --bucket B --catalog C
      B the restricted bucket, C the data lake (the catalogue). env from data ncore-export: RUN_ID (allocated by the
      launcher), NCORE_SOURCE, NCORE_DRIVE, NCORE_RUN, DEST_REGION; from the job definition: NCORE_EXPORT_TARGETS
      (<region>=<artifacts bucket>,…: the only buckets that the role writes).

It fences the drive and claims the run first. It reads ncore/…/run_id=<NCORE_RUN>/checks/checks.json (a PASS of this
drive and run only) and copies only the files that ncore_convert.export_files lists: the sequence's sequence.sha256,
<seq>.json and stores, georeference.json, the projection images and the check videos, then, after the fence again,
checks.json last (the bytes that it checked). The bytes of sequence.sha256 must hash to checks.json's sequence_sha256
and each file of the sequence to its line: another file is refused (sha256:<file>). A PASS checks.json without
sequence_sha256 is refused (checks:sequence_sha256): its window is converted again with data ncore.
Each file goes through the job's disk: the source is in the home Region, the target can be in another. The
run ends with run.json in runs/stage=ncore-export/dt=<dt>/run_id=<RUN_ID>/ of the restricted bucket and the final
status. It prints the launch nurec / launch autolabel values of the copy.
Exit codes: 0 copied, 1 refused or failed (run.json says why), 2 a bad env var, a fenced drive or no claim (nothing
            written)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find the modules next to this one under python3 -I

import ncore_convert as NC  # noqa: E402  (standard library at import: recording_rig, recording_s3)
from recording_s3 import error_code  # noqa: E402

STAGE = "ncore-export"
RUN_SCHEMA = "physical-ai/run-manifest"  # run.json (scripts/lineage/run_manifest.py SCHEMA)
CONTENT_TYPES = {".json": "application/json", ".png": "image/png", ".mp4": "video/mp4"}


class Refused(Exception):
    """A reason not to copy (run.json's reasons)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def targets(text: str) -> dict[str, str]:
    """NCORE_EXPORT_TARGETS (<region>=<bucket>,…) -> {region: bucket}."""
    out = {}
    for item in (text or "").split(","):
        region, _, bucket = item.strip().partition("=")
        if region and bucket:
            out[region] = bucket
    return out


def job_values(L, env) -> dict | None:
    """The values of data ncore-export, each by its rule; None (printed) if one breaks it."""
    v = {k: env.get(k) or "" for k in ("RUN_ID", "NCORE_SOURCE", "NCORE_DRIVE", "NCORE_RUN", "DEST_REGION")}
    if not (
        L.RUN_ID_RE.fullmatch(v["RUN_ID"])
        and L.RUN_ID_RE.fullmatch(v["NCORE_RUN"])
        and L.SOURCE_RE.fullmatch(v["NCORE_SOURCE"])
        and L.DRIVE_ID_RE.fullmatch(v["NCORE_DRIVE"])
    ):
        print("unexpected environment: " + " ".join(f"{k}={v[k][:80]!r}" for k in v), file=sys.stderr)
        return None
    return {
        "run_id": v["RUN_ID"],
        "source": v["NCORE_SOURCE"],
        "drive": v["NCORE_DRIVE"],
        "ncore_run": v["NCORE_RUN"],
        "region": v["DEST_REGION"],
    }


def plan(doc, v: dict) -> list[str]:
    """checks.json of the NCore run -> the files to copy (relative to its folder; checks/checks.json last). Refused
    unless it is a PASS of this source, drive and run with names by the rules (ncore_convert.export_files)."""
    if not isinstance(doc, dict) or doc.get("source") != v["source"] or doc.get("drive") != v["drive"]:
        raise Refused("checks:drive")
    files, errors = NC.export_files(doc, v["ncore_run"])
    if errors:
        raise Refused(*(f"checks:{e}" for e in errors))
    return files


def _run_json(v: dict, bucket: str, dest: str, prefix: str, final: dict, L) -> dict:
    """run.json of the export (the fields of scripts/lineage/run_manifest.py that its readers take)."""
    run_uri = f"s3://{bucket}/{L.run_prefix(STAGE, v['run_id'], 'restricted')}"
    ok = not final["reasons"]
    return {
        "schema": RUN_SCHEMA,
        "schema_version": 2,
        "stage": STAGE,
        "run_id": v["run_id"],
        "status": "SUCCEEDED" if ok else "FAILED",
        "exit_code": 0 if ok else 1,
        "started": final["started"],
        "finished": _now(),
        "run_uri": run_uri,
        "manifest_uri": run_uri + "run.json",
        "parents": [
            {
                "stage": "ncore",
                "run_id": v["ncore_run"],
                "run_uri": f"s3://{bucket}/{L.run_prefix('ncore', v['ncore_run'], 'restricted')}",
            }
        ],
        "inputs": [{"uri": f"s3://{bucket}/{prefix}checks/checks.json", "name": "checks"}],
        "outputs": [{"uri": f"s3://{dest}/{prefix}", "name": "ncore_copy"}] if ok else [],
        "models": [],
        "containers": [],
        "params": {
            "drive": v["drive"],
            "source": v["source"],
            "ncore_run": v["ncore_run"],
            "region": v["region"],
            "files": len(final["copied"]),
            "reasons": final["reasons"],
        },
        "timings": [],
    }


def run_job(s3, bucket: str, catalog: str, env=os.environ, dest_s3=None) -> int:
    """The export (module doc). s3: the client of the home Region (the restricted bucket and the catalogue); dest_s3:
    the client of DEST_REGION (default: a boto3 client there)."""
    dc = NC.drive_catalog()
    L, RC = dc.L, dc.RC
    v = job_values(L, env)
    if v is None:
        return 2
    dest = targets(env.get("NCORE_EXPORT_TARGETS", "")).get(v["region"])
    if not dest:
        print(
            f"refused: DEST_REGION={v['region'][:40]!r} has no artifacts bucket of this deployment "
            f"(NCORE_EXPORT_TARGETS: the GPU Regions of [global] gpu_regions in pai.toml)",
            file=sys.stderr,
        )
        return 2
    store = RC.Boto3Store(catalog, RC.host_region(env) or "", client=s3)
    why = NC._fenced(dc, store, v["drive"])
    try:
        if why:
            raise RC.Refused(why)
        rec, _ = RC.claim(
            store, STAGE, v["run_id"], compute=RC.compute_ids(env, RC.Imds({"AWS_EC2_METADATA_DISABLED": "true"}))
        )
    except (ValueError, RC.CatalogError) as e:
        print(f"refused: {e}: nothing is copied", file=sys.stderr)
        return 2
    job = dc.Job(STAGE, v["run_id"], rec["attempt"])
    prefix = L.drive_prefix("ncore", v["source"], v["drive"], v["ncore_run"])
    final = {"started": _now(), "copied": [], "reasons": []}
    doc = None
    try:
        got = s3.get_object(Bucket=bucket, Key=L.ncore_checks_key(v["source"], v["drive"], v["ncore_run"]))
        body = got["Body"].read(NC.READABLE_MAX_BYTES + 1)
        if len(body) > NC.READABLE_MAX_BYTES:
            raise Refused("checks:too_large")
        doc = json.loads(body)
        files = plan(doc, v)
        if dest_s3 is None:
            import boto3

            dest_s3 = boto3.client("s3", region_name=v["region"])
        # The frames are unblurred camera pixels: the copy is unredacted, as the restricted original
        put, pii = dc.s3_put().put, L.PII_CLASSES[0]
        # {file: sha256} of sequence.sha256, which comes first
        lines = None
        with tempfile.TemporaryDirectory() as work:
            local = Path(work) / "file"
            for rel in files:
                ctype = CONTENT_TYPES.get(Path(rel).suffix, "application/octet-stream")
                if rel == "checks/checks.json":  # last, and only while the drive is active: the bytes it checked
                    why = NC._fenced(dc, store, v["drive"])
                    if why:
                        raise Refused(f"fenced:{why}")
                    put(dest_s3, dest, prefix + rel, body=body, pii=pii, run=v["run_id"], content_type=ctype)
                else:
                    s3.download_file(bucket, prefix + rel, str(local))
                    name = rel.removeprefix("sequence/")
                    if rel == f"sequence/{NC.SEQUENCE_SHA256}":
                        lines = NC.sequence_lines(local.read_bytes(), doc["sequence_sha256"])
                        want = {f.removeprefix("sequence/") for f in files if f.startswith("sequence/")} - {name}
                        if lines is None or set(lines) != want:
                            raise Refused(f"sha256:{name}")
                    elif rel.startswith("sequence/") and (lines is None or NC.file_sha256(local) != lines[name]):
                        raise Refused(f"sha256:{name}")
                    put(dest_s3, dest, prefix + rel, path=local, pii=pii, run=v["run_id"], content_type=ctype)
                    local.unlink()
                final["copied"].append(rel)
                print(f"copied {rel}")
    except Refused as r:
        final["reasons"] = list(r.args)
    except Exception as e:  # an unexpected error fails the run too
        final["reasons"] = [f"error:{error_code(e) or type(e).__name__}"]
    dc.job_end(
        store,
        job,
        succeeded=True,
        passed=not final["reasons"],
        run_store=RC.Boto3Store(bucket, store.region, client=s3),
        run_json=_run_json(v, bucket, dest, prefix, final, L),
    )
    if final["reasons"]:
        for r in final["reasons"]:
            print(f"refused: {r}", file=sys.stderr)
        print(f"copied {len(final['copied'])} files before it stopped (checks.json last: the copy is not complete)")
        return 1
    print(f"copied {len(final['copied'])} files: s3://{bucket}/{prefix} -> s3://{dest}/{prefix}")
    for line in NC.launch_values(doc, f"s3://{dest}/{prefix}sequence/"):
        print(line)
    return 0


def main(argv: list[str] | None = None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--bucket", required=True, help="the restricted bucket")
    ap.add_argument("--catalog", required=True, help="the data lake bucket (the drive records and the run records)")
    args = ap.parse_args(argv)
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    return run_job(s3, args.bucket, args.catalog)


if __name__ == "__main__":
    sys.exit(main())
