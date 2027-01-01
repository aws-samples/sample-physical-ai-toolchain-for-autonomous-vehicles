#!/usr/bin/env python3
"""fetch_models.py — download the launch nurec-render weights at a pinned revision, copy them out of the HF cache (the
container cannot follow its symlinks) and check the copies against the Hub's record of that revision (runs on the host).

  fetch_models.py --repo <repo> --revision <40 hex> --dest <dir> [--include <pattern>…] [--pin <path>=<sha256>…]

The check reads the copies, the bytes that the container reads: the shared cache is writable. .pkl / .pt / .pth files
load with pickle (torch.load), so nothing reads them before the check. Exit 1: a file differs (the copies are
removed). Exit 2: the gate or the token refuses the access, and the runner keeps only the render.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys

CHUNK = 1 << 20


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path: str) -> str:
    """The git blob ID (sha1) that the Hub's tree lists for a non-LFS file."""
    h = hashlib.sha1(usedforsecurity=False)
    h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def wanted(path: str, include: list[str]) -> bool:
    return not include or any(fnmatch.fnmatch(path, p) for p in include)


def check(files: list[tuple[str, str | None, str | None]], root: str, pins: dict[str, str]) -> list[str]:
    """A message per file [(path, LFS sha256 or None, blob_id)] under root that differs from the revision or pin."""
    err = []
    for path, lfs, blob in files:
        local = os.path.join(root, path)
        if not os.path.isfile(local):
            err.append(f"{path}: not downloaded")
            continue
        if lfs:
            got = sha256(local)
            if got != lfs:
                err.append(f"{path}: sha256 {got} is not the Hub's {lfs} at this revision")
            if path in pins and got != pins[path]:
                err.append(f"{path}: sha256 {got} is not the pinned {pins[path]}")
        elif blob and git_blob_sha1(local) != blob:
            err.append(f"{path}: git blob differs from the Hub's {blob} at this revision")
        elif path in pins:
            err.append(f"{path}: pinned by sha256 but not an LFS file on the Hub")
    missing = sorted(set(pins) - {p for p, _, _ in files})
    err += [f"{p}: pinned but not in the revision" for p in missing]
    return err


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--include", action="append", default=[])
    ap.add_argument("--pin", action="append", default=[])
    a = ap.parse_args(argv)
    if len(a.revision) != 40 or any(c not in "0123456789abcdef" for c in a.revision):
        print(f"{a.repo}: revision {a.revision!r} must be a 40-hex commit", file=sys.stderr)
        return 1
    pins = dict(p.split("=", 1) for p in a.pin)
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    try:
        tree = [
            f
            for f in HfApi().list_repo_tree(a.repo, recursive=True, revision=a.revision)
            if getattr(f, "blob_id", None) is not None and wanted(f.path, a.include)
        ]
        snap = snapshot_download(a.repo, revision=a.revision, allow_patterns=a.include or None)
    except (GatedRepoError, RepositoryNotFoundError) as e:
        print(
            f"{a.repo}@{a.revision[:12]}: access refused ({type(e).__name__}): accept the licence on the model page "
            "with the account of the HF token",
            file=sys.stderr,
        )
        return 2
    except HfHubHTTPError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        print(f"{a.repo}@{a.revision[:12]}: Hub error {code}", file=sys.stderr)
        return 2 if code in (401, 403) else 1
    files = [(f.path, f.lfs.sha256 if f.lfs else None, f.blob_id) for f in tree]
    if not files:
        print(f"{a.repo}@{a.revision[:12]}: no file matches {a.include}", file=sys.stderr)
        return 1
    copied = []
    for path, _, _ in files:
        src, out = os.path.join(snap, path), os.path.join(a.dest, path)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copyfile(src, out)  # the real file behind the symlink
            copied.append(out)
    err = check(files, a.dest, pins)  # the copies, which the container reads
    if err:
        for out in copied:
            os.remove(out)
        print(f"{a.repo}@{a.revision[:12]}: " + "; ".join(err), file=sys.stderr)
        return 1
    total = sum(os.path.getsize(out) for out in copied)
    print(
        json.dumps(
            {
                "repo": a.repo,
                "revision": a.revision,
                "files": len(files),
                "bytes": total,
                "sha256": {p: s for p, s, _ in files if s and p in pins},
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
