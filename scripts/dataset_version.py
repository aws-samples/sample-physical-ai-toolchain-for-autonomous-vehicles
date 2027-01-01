#!/usr/bin/env python3
"""dataset_version.py: the one reader of a dataset version, datasets/<kind>/dataset=<name>/version=v<NNN>/.

Standard library and Python 3.9 syntax: bin/search_eval.py and bin/flywheel.py load it by path. A writer writes COMPLETE
(the manifest's sha256) last (docs/design/s3-layout.md). A reader hashes the manifest bytes and never compares an ETag,
which is no content hash for a multipart or KMS object. The store: get(key, limit) -> (body, etag) or None.
"""

from __future__ import annotations

import hashlib
import json
import re

DONE, REVOKED, VERSION, MANIFEST = "COMPLETE", "REVOKED", "version.json", "manifest.jsonl"
MANIFEST_MAX = 4 << 20  # bytes, unless the caller gives another limit
VERSION_MAX = 1 << 20  # bytes of version.json
MARKER_MAX = 1 << 10  # bytes of COMPLETE and REVOKED

_KIND = "[a-z][a-z0-9-]{0,31}"
_NAME = "[a-z0-9][a-z0-9_.-]{0,63}"  # a dataset name of the layout (stacks/layout.py _NAME)
PREFIX_RE = re.compile(rf"datasets/({_KIND})/dataset=({_NAME})/version=v([0-9]{{3}})/")
_SHA = re.compile("[0-9a-f]{64}")
_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


class Refused(Exception):
    """A version that no reader opens. The text is one line for the reader to print."""


def ref(kind: str, name: str, version: int, sha256: str) -> str:
    """<kind>/<name>@v<NNN>#sha256:<hex64>: the reference of one version by its content."""
    return f"{kind}/{name}@v{version:03d}#sha256:{sha256}"


def ref_re(kind: str) -> re.Pattern:
    """The reference forms that a reader of kind takes (groups: name, version, sha256). A sha256 needs a version."""
    if not re.fullmatch(_KIND, kind):
        raise ValueError(f"{kind[:40]!r} is not a dataset kind")
    return re.compile(rf"(?:{kind}/)?({_NAME})(?:@v([0-9]{{3}})(?:#sha256:([0-9a-f]{{64}}))?)?")


def _body(store, key: str, limit: int):
    """The bytes of key (at most limit + 1), or None. The ETag is never read."""
    got = store.get(key, limit=limit)
    return None if got is None else got[0]


def is_open(store, prefix: str) -> bool:
    """Whether the version in prefix has COMPLETE and no REVOKED."""
    return _body(store, prefix + DONE, MARKER_MAX) is not None and _body(store, prefix + REVOKED, MARKER_MAX) is None


def open_version(
    store, prefix: str, *, expect_sha256=None, recorded_by: str = "the reference", manifest_max: int = MANIFEST_MAX
) -> tuple:
    """(version.json, manifest bytes, rows or None for a non-.jsonl manifest, warnings) of the version in prefix.

    Refused unless it has COMPLETE and no REVOKED, version.json names this version, and the manifest fits manifest_max
    and hashes to COMPLETE, version.json and expect_sha256 if given. warnings never refuse (empty: no licence record is
    checked).
    """
    m = PREFIX_RE.fullmatch(prefix) if isinstance(prefix, str) else None
    if not m:
        raise Refused(
            f"{str(prefix)[:120]!r} is not a dataset version (datasets/<kind>/dataset=<name>/version=v<NNN>/)"
        )
    if expect_sha256 is not None and not (isinstance(expect_sha256, str) and _SHA.fullmatch(expect_sha256)):
        raise Refused(f"{recorded_by} names no manifest sha256 (64 lower-case hex)")
    kind, name, version = m.group(1), m.group(2), "v" + m.group(3)
    what = f"{kind}/{name}@{version}"
    done = _body(store, prefix + DONE, MARKER_MAX)
    if done is None:
        raise Refused(f"{what}: no {DONE} in {prefix}: the version is not complete, and no reader opens it")
    if _body(store, prefix + REVOKED, MARKER_MAX) is not None:
        raise Refused(f"{what}: revoked ({prefix}{REVOKED}), and no reader opens it")
    raw = _body(store, prefix + VERSION, VERSION_MAX)
    try:
        doc = json.loads(raw.decode("utf-8")) if raw is not None and len(raw) <= VERSION_MAX else None
    except (UnicodeDecodeError, ValueError):
        doc = None
    if not isinstance(doc, dict) or (doc.get("kind"), doc.get("dataset"), doc.get("version")) != (kind, name, version):
        raise Refused(f"{what}: {VERSION} is not that of the kind {kind}, the dataset {name} and the version {version}")
    file = doc.get("manifest", MANIFEST)
    if not isinstance(file, str) or not _FILE.fullmatch(file) or file in (DONE, REVOKED, VERSION):
        raise Refused(f"{what}: {VERSION} names no manifest file")
    body = _body(store, prefix + file, manifest_max)
    if body is None:
        raise Refused(f"{what}: no {file} in {prefix}")
    if len(body) > manifest_max:
        raise Refused(f"{what}: {file} is larger than {manifest_max} bytes")
    sha = hashlib.sha256(body).hexdigest()
    if done.decode("utf-8", "replace").strip() != sha or doc.get("manifest_sha256") != sha:
        raise Refused(f"{what}: the sha256 of {file} is not that of {DONE} and {VERSION}")
    if expect_sha256 is not None and sha != expect_sha256:
        raise Refused(
            f"{what}: the version is not the one that {recorded_by} recorded (manifest sha256 {sha[:12]}, "
            f"not {expect_sha256[:12]})"
        )
    rows = None
    if file.endswith(".jsonl"):
        try:
            rows = [json.loads(x) for x in body.decode("utf-8").splitlines() if x.strip()]
        except (UnicodeDecodeError, ValueError):
            raise Refused(f"{what}: {file} is not JSON lines") from None
    return doc, body, rows, []
