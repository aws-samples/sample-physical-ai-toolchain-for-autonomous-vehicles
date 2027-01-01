"""tree_digest.py: the SHA256SUMS of a tree and its digest (docs/design/alpamayo-export.md D11).

SHA256SUMS is in sha256sum's format with paths relative to the tree, sorted by the path bytes. The digest is its
sha256. checkpoint.SHA256SUMS and onnx/SHA256SUMS use the same rule. Standard library only.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat

NAME = "SHA256SUMS"
# sha256sum escapes newline and backslash
_BAD_NAME = re.compile(r"[\x00-\x1f\x7f\\]")


class TreeError(ValueError):
    """A symbolic link, an entry that is not a regular file, or a name that SHA256SUMS cannot hold."""


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files(root: str) -> list[str]:
    """The relative paths of the regular files under root. Raises TreeError if the tree breaks the rule."""
    out = []
    for d, dirs, names in os.walk(root):
        for n in dirs + names:
            p = os.path.join(d, n)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            mode = os.lstat(p).st_mode
            if stat.S_ISLNK(mode):
                raise TreeError(f"{rel}: a symbolic link")
            if _BAD_NAME.search(rel):
                raise TreeError(f"{rel!r}: a control character or backslash in the name")
            if n in names:
                if not stat.S_ISREG(mode):
                    raise TreeError(f"{rel}: not a regular file")
                out.append(rel)
    return out


def sums(root: str, names: list[str]) -> str:
    """The SHA256SUMS content for names (paths relative to root)."""
    return "".join(f"{file_sha256(os.path.join(root, r))}  {r}\n" for r in sorted(names, key=lambda r: r.encode()))


def digest(text: str) -> str:
    """The digest of SHA256SUMS content (its sha256)."""
    return hashlib.sha256(text.encode()).hexdigest()


def write(root: str) -> str:
    """Writes root/SHA256SUMS for all other files under root and returns its digest."""
    text = sums(root, [r for r in files(root) if r != NAME])
    with open(os.path.join(root, NAME), "w", encoding="utf-8") as f:
        f.write(text)
    return digest(text)
