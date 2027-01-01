"""`labels download`: a complete labelling package from the artifacts bucket to a local folder, each file checked.
It refuses a PhysicalAI-AV sequence. batch.json is never sent to a labelling tool: it holds the sequence, its absolute
times and rig poses (docs/design/external-labelling.md)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from pipeline_cli.core import repo
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound

PK = repo.load("scripts/labelling/package.py")
SRC = repo.load("scripts/lineage/sources.py")  # the one rule of what PhysicalAI-AV data is
CONFIDENTIAL = "PhysicalAI-AV data stays in the account and on the desktop: it is never downloaded for a labelling tool"
S3_FOLDER = re.compile(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(.+/)")
FILE_MAX = 64 << 20  # one PCD of a dense lidar frame, or a camera JPEG


def package_prefix(uri: str, name: str) -> tuple[str, str]:
    """(bucket, key prefix) of the package that labels export staged, else BadKey."""
    m = S3_FOLDER.fullmatch(uri or "")
    if not m:
        raise BadKey(f"--sequence-s3 {str(uri)[:200]!r}: s3://<artifacts-bucket>/<sequence folder>/")
    try:
        return m.group(1), repo.layout().sequence_labelling_prefix(m.group(2), name)
    except ValueError as e:
        raise BadKey(str(e)) from None


def _get(s3, bucket: str, key: str, limit: int) -> bytes | None:
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read(limit + 1)
    except Exception as e:  # noqa: BLE001
        if getattr(e, "response", {}).get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound"):
            return None
        raise
    if len(body) > limit:
        raise Forbidden(f"s3://{bucket}/{key}: larger than {limit >> 20} MiB")
    return body


def download(reader, uri: str, name: str, dest: Path) -> dict:
    """The package into dest, a new or empty folder. batch.json is read first: the export writes it last, so a
    package without it is not complete."""
    bucket, prefix = package_prefix(uri, name)
    # The export refuses it too. This is the last step that knows the sequence before the data leaves
    if SRC.confidential_source(uri):
        raise Forbidden(f"{uri}: {CONFIDENTIAL}")
    if bucket != reader.bucket_or_404("gpu"):
        raise BadKey(f"{uri}: not a folder of the artifacts bucket of {reader.aws.region} (--region)")
    reader.check_key("gpu", prefix)
    dest = Path(dest)
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise Forbidden(f"{dest}: not a new or empty folder (a download never overwrites)")
    s3 = reader.aws.client("s3", "gpu")
    batch_body = _get(s3, bucket, prefix + PK.BATCH_JSON, PK.JSON_MAX)
    if batch_body is None:
        raise NotFound(
            f"no s3://{bucket}/{prefix}{PK.BATCH_JSON}: the export has not ended, or did not pass (its run's "
            "run.json says why)"
        )
    pkg_body = _get(s3, bucket, f"{prefix}{PK.PACKAGE_DIR}/{PK.PACKAGE_JSON}", PK.JSON_MAX)
    try:
        package, batch = (json.loads(pkg_body) if pkg_body is not None else None), json.loads(batch_body)
    except ValueError:
        raise Forbidden(f"s3://{bucket}/{prefix}: package.json or batch.json is not JSON") from None
    errors = PK.package_errors(package) or PK.batch_errors(batch, package, hashlib.sha256(pkg_body).hexdigest())
    if errors:
        raise Forbidden(f"s3://{bucket}/{prefix}: not a labelling package ({'; '.join(errors[:3])})")
    if any(SRC.confidential_source(v) for v in batch["sequence"].values()):
        raise Forbidden(f"s3://{bucket}/{prefix}: {CONFIDENTIAL}")
    total = 0
    for rel, want in sorted(package["files"].items()):
        body = _get(s3, bucket, f"{prefix}{PK.PACKAGE_DIR}/{rel}", FILE_MAX)
        if body is None or hashlib.sha256(body).hexdigest() != want:
            raise Forbidden(f"{PK.PACKAGE_DIR}/{rel}: missing, or not the sha256 of package.json")
        path = dest / PK.PACKAGE_DIR / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        total += len(body)
    (dest / PK.PACKAGE_DIR / PK.PACKAGE_JSON).write_bytes(pkg_body)
    # mode 600 from its first byte
    with os.fdopen(os.open(dest / PK.BATCH_JSON, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(batch_body)
    return {
        "dir": str(dest),
        "package": package["package"],
        "samples": len(package["samples"]),
        "frames": sum(len(s["frames"]) for s in package["samples"]),
        "cameras": sorted(package["cameras"]),
        "files": len(package["files"]),
        "bytes": total,
    }
