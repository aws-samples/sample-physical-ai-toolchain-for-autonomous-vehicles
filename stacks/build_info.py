"""_build.json: the git sha and script digests of the last deploy, for run.json (scripts/lineage/run_manifest.sh). It
holds no secrets or account IDs. It goes in the Scripts BucketDeployment, as two BucketDeployments prune each other's
files. The module level is standard library only: bin/pipeline-run.sh runs `python3 -I stacks/build_info.py compare`."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if __package__:  # the synth and the tests
    from stacks import pins
else:  # python3 -I: no package and no folder on sys.path
    _spec = importlib.util.spec_from_file_location("_pai_build_info_pins", REPO_ROOT / "stacks/pins.py")
    pins = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(pins)
_HEX64 = re.compile(r"[0-9a-f]{64}")
# Bytecode and dot files, which scripts/ does not track. A CDK glob without "/" matches a file or folder name
SCRIPTS_EXCLUDE = ("**/__pycache__", "*.pyc", ".*")


def _git(*args: str) -> str | None:
    try:
        p = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


@functools.lru_cache(maxsize=1)
def build_info() -> dict:
    sha = _git("rev-parse", "HEAD")
    # Tracked files only: untracked files are often not in the deployed assets
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_sha": sha, "git_dirty": bool(dirty) if sha and dirty is not None else None}


def stamp() -> str:
    """Changes with each commit and with uncommitted changes (empty without git). Put it in the properties of a
    custom resource that must run on each deploy: CloudFormation calls it only when its properties change."""
    info = build_info()
    return f"{info['git_sha'] or ''}{'+dirty' if info['git_dirty'] else ''}"


def generated_scripts() -> dict[str, str]:
    """The synth-time files that the Scripts BucketDeployment writes under code/scripts/ (key -> content).
    catalog.env and lineage/_build.json are not in it."""
    return {
        **{key: render() for key, render in pins.GENERATED.items()},
        "layout.py": (REPO_ROOT / "stacks/layout.py").read_text(encoding="utf-8"),
        "stages.py": (REPO_ROOT / "stacks/sfn_runner/stages.py").read_text(encoding="utf-8"),
    }


def scripts_sha256(tree: Path, generated: dict[str, str]) -> str:
    """SHA-256 of what a deploy writes under code/scripts/: tree without SCRIPTS_EXCLUDE, with the generated files
    over it. So a pin change alone gives another digest too. run_manifest.py hashes it into the run's identity
    (docs/orchestration.md)."""
    files = {}
    for p in tree.rglob("*"):
        rel = p.relative_to(tree)
        if p.is_file() and p.suffix != ".pyc" and not any(s == "__pycache__" or s.startswith(".") for s in rel.parts):
            files[rel.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    files.update((k, hashlib.sha256(v.encode("utf-8")).hexdigest()) for k, v in generated.items())
    return hashlib.sha256("".join(f"{k}\t{v}\n" for k, v in sorted(files.items())).encode("utf-8")).hexdigest()


def compare(deployed) -> dict[str, str]:
    """A deployed _build.json (parsed; None if not read) against this checkout: same, differs or unknown (no digest)
    for each of scripts_sha256 and pins_sha256."""
    want = {
        "scripts_sha256": scripts_sha256(REPO_ROOT / "scripts", generated_scripts()),
        "pins_sha256": pins.source_sha256(),
    }
    got = deployed if isinstance(deployed, dict) else {}
    return {
        k: ("same" if got[k] == v else "differs")
        if isinstance(got.get(k), str) and _HEX64.fullmatch(got[k])
        else "unknown"
        for k, v in want.items()
    }


def source(object_key: str = "_build.json", **digests: str):
    """_build.json at object_key: build_info() and the stack's digests."""
    from aws_cdk import aws_s3_deployment as s3d  # here, so that the module level needs no CDK

    return s3d.Source.json_data(object_key, {**build_info(), **digests})


if __name__ == "__main__":
    # An empty or bad input gives unknown
    if sys.argv[1:] != ["compare"]:
        print("usage: python3 stacks/build_info.py compare < <deployed lineage/_build.json>", file=sys.stderr)
        sys.exit(2)
    try:
        doc = json.loads(sys.stdin.read() or "null")
    except ValueError:
        doc = None
    for name, state in compare(doc).items():
        print(name, state)
