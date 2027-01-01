#!/usr/bin/env python3
"""s3_put.py: the one write path of the lake writers that make their own S3 calls (boto3 only).

Every object that it writes has the PII tag pai-pii=<class>, the run in x-amz-meta-pai-run, the Intelligent-Tiering
class and a checksum, so a clip, a sidecar or a record never sits in the lake without its class (docs/design/s3-layout.md
"PII classes"). It refuses a class that is not one of layout.PII_CLASSES and a missing run: fail closed.

  put(s3, bucket, key, body=b"…" | path="file", pii="redacted", run="<run-id>", content_type="video/mp4", **kw)
  python3 s3_put.py cp FILE s3://bucket/key --pii <class> --run <run-id> [--content-type TYPE]   (for a shell caller)

clip_class(anonymised, private_places): the class of a clip. Unredacted unless the anonymise job made the video;
redacted when it did and the source has no private_places (a place can identify a person without a face).
Not for the restricted bucket (outside layout.PII_PREFIXES) and not for the catalogue records (run_catalog.py).
"""

import argparse
import importlib.util
import os
import re
import sys
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))


def _layout():
    """stacks/layout.py next to this file (a job's /tmp, a Lambda folder), else the checkout's, by path."""
    for p in (os.path.join(HERE, "layout.py"), os.path.join(HERE, "..", "stacks", "layout.py")):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("_pai_layout_s3_put", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("layout.py")


L = _layout()
STORAGE_CLASS = "INTELLIGENT_TIERING"
_RUN = re.compile(r"[A-Za-z0-9._:-]{1,128}")  # a run ID, or the name of a writer with none (the tags Lambda)


def valid_run(run) -> bool:
    return isinstance(run, str) and _RUN.fullmatch(run) is not None


def clip_class(anonymised: bool, private_places: bool) -> str:
    if not anonymised or private_places:
        return L.PII_CLASSES[0]
    return "redacted"


def args_of(pii: str, run: str, content_type=None, **kw) -> dict:
    """The S3 arguments of one write (put_object keywords; upload_file ExtraArgs take the same names). ValueError for a
    class or a run that breaks the rules."""
    if pii not in L.PII_CLASSES:
        raise ValueError(f"pii={pii!r}: expected one of {', '.join(L.PII_CLASSES)}")
    if not valid_run(run):
        raise ValueError(f"run={str(run)[:40]!r}: expected a run ID (the writer's run, x-amz-meta-{L.RUN_META})")
    out = {
        "Tagging": urllib.parse.urlencode({L.PII_TAG: pii}),
        "Metadata": {L.RUN_META: run},
        "StorageClass": STORAGE_CLASS,
        **kw,
    }
    if not any(k.startswith("Checksum") for k in out):  # a caller's own checksum stays
        out["ChecksumAlgorithm"] = "CRC32"
    if content_type:
        out["ContentType"] = content_type
    return out


def put(s3, bucket: str, key: str, *, body=None, path=None, pii: str, run: str, content_type=None, **kw):
    """One object: body (bytes) with put_object, or path (a file) with upload_file."""
    if (body is None) == (path is None):
        raise ValueError("give body or path")
    extra = args_of(pii, run, content_type, **kw)
    if path is not None:
        return s3.upload_file(str(path), bucket, key, ExtraArgs=extra)
    return s3.put_object(Bucket=bucket, Key=key, Body=body, **extra)


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cp", help="upload FILE to s3://bucket/key with its class and run")
    c.add_argument("file")
    c.add_argument("uri", help="s3://bucket/key")
    c.add_argument("--pii", required=True, choices=L.PII_CLASSES)
    c.add_argument("--run", required=True)
    c.add_argument("--content-type")
    a = ap.parse_args(argv)
    u = urllib.parse.urlparse(a.uri)
    if u.scheme != "s3" or not u.netloc or not u.path.lstrip("/"):
        ap.error("uri: expected s3://bucket/key")
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    try:
        put(s3, u.netloc, u.path.lstrip("/"), path=a.file, pii=a.pii, run=a.run, content_type=a.content_type)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
