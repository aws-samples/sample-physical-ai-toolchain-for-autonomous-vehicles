#!/usr/bin/env python3
"""curator_dockerfile.py: the rules of the Cosmos Curator image cache (ECR pai-auto/cache/cosmos-curate).

The cosmos-curate Dockerfile (package/cosmos_curate/default.dockerfile.jinja2, rendered by upstream's
`cosmos-curate image build --dry-run`) builds on one tag of nvcr.io/nvidia/cuda (NVIDIA Deep Learning Container
License, THIRD_PARTY_LICENSES.md), and the Curator image of ECR builds on no other image. Thus, before the build,
CodeBuild (scripts/cache_fill.sh FILL=curator) pins the Dockerfile here and refuses anything that brings in another
image:
  - FROM: the base of curator_images in pins/cache.json (deployed as code/scripts/cache_manifest.json; an nvidia/cuda
    tag) is pinned to the digest of its index (base_digest). A FROM that names an earlier stage stays. A FROM of
    another image or of a variable ($X) is refused.
  - COPY / ADD --from= and RUN --mount=...,from= can name only an earlier stage (an image name makes the build pull
    that image).
  - The leading # syntax= directive is removed. It pulls and runs the named frontend image. Without it, the frontend
    in the digest-pinned BuildKit (buildkit_image) reads the file. # escape= is refused.

Usage (standard library only; cache_fill.sh, run_curate.sh and bin/cache-fill.sh call it):
  python3 curator_dockerfile.py entries <manifest>                  name ref commit tag, one line each (2 if the
                                                                    manifest fails the checks)
  python3 curator_dockerfile.py commit <manifest> <ref>             the commit (40 hex) of a pinned release. Prints
                                                                    nothing and exits 1 if the release is not pinned,
                                                                    2 if the manifest cannot be read
  python3 curator_dockerfile.py tag <manifest> <ref> <commit>       the cache tag of that release and commit. Prints
                                                                    nothing and exits 1 if the release is not pinned
                                                                    or the commit differs
  python3 curator_dockerfile.py pin <Dockerfile> <manifest> <name>  pins the file in place and prints "pinned". If it
                                                                    refuses something, it writes nothing and exits 2
Tag: <ref>-<first 12 hex of the commit>-cuda-<first 12 hex of the base digest> (the same rule as
stacks/base_stack.py curator_pinned_tags). ECR tags are immutable, so a change of either value gives a different tag.
"""

from __future__ import annotations

import json
import re
import sys

ENTRIES = "curator_images"
# DLC images only (nvcr.io and Docker Hub serve the same bytes of nvidia/cuda)
_BASE = re.compile(r"(?:nvcr\.io/|docker\.io/)?nvidia/cuda:[A-Za-z0-9._-]+")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_REF = re.compile(r"[A-Za-z0-9._-]{1,64}")
_NAME = re.compile(r"[a-z0-9_]+")
_FROM = re.compile(r"FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+AS\s+(\S+))?\s*$", re.I)
_DIRECTIVE = re.compile(r"#\s*([A-Za-z]+)\s*=\s*(\S*)\s*$")


class Refused(ValueError):
    pass


def entries(manifest: dict) -> dict[str, dict]:
    """The checked entries of curator_images (name -> {ref, commit, base, base_digest}). Raises Refused on a bad
    entry."""
    out = {}
    for name, e in (manifest.get(ENTRIES) or {}).items():
        if name.startswith("_"):
            continue
        if not _NAME.fullmatch(name) or not isinstance(e, dict):
            raise Refused(f"bad {ENTRIES} entry {name!r}")
        ref, commit, base, digest = (e.get(k) for k in ("ref", "commit", "base", "base_digest"))
        if not (isinstance(ref, str) and _REF.fullmatch(ref)):
            raise Refused(f"{name}: ref must be a release tag, got {ref!r}")
        if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
            raise Refused(f"{name}: commit must be the 40-hex commit of {ref}, got {commit!r}")
        if not (isinstance(base, str) and _BASE.fullmatch(base)):
            raise Refused(f"{name}: base must be an nvidia/cuda tag (Deep Learning Container License), got {base!r}")
        if not (isinstance(digest, str) and _DIGEST.fullmatch(digest)):
            raise Refused(f"{name}: base_digest must be sha256:<64 hex>, got {digest!r}")
        out[name] = {"ref": ref, "commit": commit, "base": base, "base_digest": digest}
    if not out:
        raise Refused(f"no {ENTRIES} in the manifest")
    return out


def cache_tag(e: dict) -> str:
    return f"{e['ref']}-{e['commit'][:12]}-cuda-{e['base_digest'].split(':', 1)[1][:12]}"


def _skipped(line: str) -> bool:
    return not line.strip() or line.lstrip().startswith("#")


def _instructions(lines: list[str]) -> list[list[str]]:
    """One unit per instruction (with its continuation lines that end in '\\'). A comment or empty line outside an
    instruction is a unit of one line. As in a Dockerfile, a comment or empty line inside a continuation does not end
    the instruction (upstream's apt-get RUN has comment lines inside it)."""
    out: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if not cur and _skipped(line):
            out.append([line])
            continue
        cur.append(line)
        if _skipped(line) or line.rstrip("\n").endswith("\\"):
            continue
        out.append(cur)
        cur = []
    if cur:
        out.append(cur)
    return out


def _joined(ins: list[str]) -> str:
    """The continuation lines joined into one line (comment and empty lines inside are skipped)."""
    parts = [ins[0].rstrip("\n")] + [l.rstrip("\n") for l in ins[1:] if not _skipped(l)]
    return " ".join(p[:-1] if p.endswith("\\") else p for p in parts).strip()


def _mount_froms(text: str) -> list[str]:
    return [
        kv.split("=", 1)[1]
        for m in re.findall(r"--mount=(\S+)", text)
        for kv in m.split(",")
        if kv.lower().startswith("from=")
    ]


def pin(text: str, e: dict) -> tuple[str, list[str]]:
    """The pinned Dockerfile and notes on what changed. Raises Refused if something must be refused."""
    base, pinned = e["base"], f"{e['base']}@{e['base_digest']}"
    lines = text.splitlines(keepends=True)
    notes: list[str] = []
    # the leading parser directives, up to the first other line
    head = 0
    while head < len(lines) and (m := _DIRECTIVE.fullmatch(lines[head].strip())):
        key = m.group(1).lower()
        if key == "syntax":
            notes.append(
                f"removed the parser directive {lines[head].strip()} (the pinned BuildKit's own frontend reads it)"
            )
            lines[head] = ""
        elif key == "escape":
            raise Refused(f"unexpected parser directive {lines[head].strip()}")
        head += 1
    stages: set[str] = set()
    out: list[str] = []
    n_base = 0
    for ins in _instructions(lines):
        word = ins[0].split(None, 1)[0].upper() if ins[0].strip() and not ins[0].lstrip().startswith("#") else ""
        joined = _joined(ins)
        if word == "FROM":
            m = _FROM.match(joined)
            if not m:
                raise Refused(f"cannot read {joined[:200]}")
            image, alias = m.group(1), m.group(2)
            if "$" in image:
                raise Refused(f"FROM with a variable cannot be pinned: {joined[:200]}")
            if image.lower() in stages:
                pass
            elif image == base:
                if len(ins) != 1:
                    raise Refused(f"a FROM on more than one line: {joined[:200]}")
                ins = [re.sub(rf"(?<=\s){re.escape(base)}(?=\s|$)", pinned, ins[0], count=1)]
                notes.append(f"FROM {base} -> {pinned}")
                n_base += 1
            elif image == pinned:
                n_base += 1
            else:
                raise Refused(f"FROM {image} is not the pinned base {base} (only nvidia/cuda may be cached in ECR)")
            if alias:
                stages.add(alias.lower())
        elif word in ("COPY", "ADD"):
            for src in re.findall(r"--from=(\S+)", joined):
                if src.lower() not in stages:
                    raise Refused(f"{word} --from={src} is not an earlier stage: {joined[:200]}")
        elif word == "RUN":
            for src in _mount_froms(joined):
                if src.lower() not in stages:
                    raise Refused(f"RUN --mount from={src} is not an earlier stage: {joined[:200]}")
        out.extend(ins)
    if not n_base:
        raise Refused(f"no FROM {base} in the Dockerfile")
    return "".join(out), notes


def _manifest(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return entries(json.load(f))


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    want = {"entries": 3, "commit": 4, "tag": 5, "pin": 5}
    if want.get(cmd) != len(argv):
        print(__doc__.split("\n")[0], file=sys.stderr)
        print(
            "usage: curator_dockerfile.py entries <manifest> | commit <manifest> <ref> | "
            "tag <manifest> <ref> <commit> | "
            "pin <Dockerfile> <manifest> <name>",
            file=sys.stderr,
        )
        return 2
    try:
        if cmd in ("entries", "commit", "tag"):
            es = _manifest(argv[2])
        else:
            es = _manifest(argv[3])
            if argv[4] not in es:
                raise Refused(f"no {ENTRIES} entry {argv[4]!r}")
    except (Refused, OSError, json.JSONDecodeError) as err:
        print(f"FAIL: {err}", file=sys.stderr)
        return 2
    if cmd == "entries":
        for name, e in es.items():
            print(name, e["ref"], e["commit"], cache_tag(e))
        return 0
    if cmd == "commit":
        hit = [e for e in es.values() if e["ref"] == argv[3]]
        if not hit:
            print(f"{argv[3]} is not a pinned Curator release in the manifest ({ENTRIES})", file=sys.stderr)
            return 1
        print(hit[0]["commit"])
        return 0
    if cmd == "tag":
        ref, commit = argv[3], argv[4]
        hit = [e for e in es.values() if e["ref"] == ref]
        if not hit:
            print(f"{ref} is not a pinned Curator release in the manifest ({ENTRIES})", file=sys.stderr)
            return 1
        if hit[0]["commit"] != commit:
            print(f"{ref} is {commit or '(unknown)'} here, not the pinned {hit[0]['commit']}", file=sys.stderr)
            return 1
        print(cache_tag(hit[0]))
        return 0
    path, e = argv[2], es[argv[4]]
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        out, notes = pin(text, e)
    except Refused as err:
        print(f"FAIL: {path}: {err}", file=sys.stderr)
        return 2
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    for n in notes:
        print(f"  {n}", file=sys.stderr)
    print("pinned")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
