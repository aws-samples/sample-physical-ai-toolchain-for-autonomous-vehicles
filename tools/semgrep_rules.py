#!/usr/bin/env python3
"""The rules of the pre-commit Semgrep hook, at the commit that pins/ci.toml pins (SEMGREP_RULES_REF).

The hook reads .semgrep-rules/, not the registry: a commit needs no network after the first fetch, and the rules
move only with a reviewed pin change. git checks every fetched object against its hash. Standard library only.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

NAME = "SEMGREP_RULES_REF"
DIR = ".semgrep-rules"
SUBDIR = "python/lang/security"
MARKER = ".pai-ref"


def pin(root: Path) -> tuple[str, str]:
    """(commit, repository URL) of SEMGREP_RULES_REF in pins/ci.toml."""
    rec = tomllib.loads((root / "pins/ci.toml").read_text())["git"][NAME]
    commit, repo = str(rec["value"]), str(rec["repo"])
    # git reads a leading - as an option, even after the repository
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"{NAME} value must be a 40-hex commit, got {commit[:60]!r}")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+/[A-Za-z0-9._/-]+", repo):
        raise RuntimeError(f"{NAME} repo must be an https:// URL, got {repo[:80]!r}")
    return commit, repo


def _git(*args: str, cwd: Path) -> str:
    # The hook's GIT_INDEX_FILE and similar must not reach this separate repository
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True, env=env).stdout.strip()


def ensure(root: Path, git=_git) -> Path:
    """The rules folder for the pinned commit: as it is when its marker names the pin, else fetched again."""
    commit, repo = pin(root)
    dest = root / DIR
    # A tracked copy would take the place of the pinned rules
    if git("ls-files", "--", DIR, cwd=root):
        raise RuntimeError(f"{DIR}/ is tracked by git: remove it from the index (git rm -r --cached {DIR})")
    if (dest / MARKER).is_file() and (dest / MARKER).read_text().strip() == commit and (dest / SUBDIR).is_dir():
        return dest / SUBDIR
    tmp = root / (DIR + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    git("init", "-q", cwd=tmp)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "--", repo, commit, cwd=tmp)
    if git("rev-parse", "FETCH_HEAD", cwd=tmp) != commit:
        raise RuntimeError(f"{repo} gave a commit other than {commit}")
    git("sparse-checkout", "set", "--no-cone", f"/{SUBDIR}/", cwd=tmp)
    git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=tmp)
    (tmp / MARKER).write_text(commit + "\n")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return dest / SUBDIR


def main() -> int:
    try:
        ensure(Path.cwd())
    except (subprocess.CalledProcessError, OSError, RuntimeError, KeyError) as e:
        detail = getattr(e, "stderr", "") or e
        print(
            f"semgrep rules: cannot get {NAME} of pins/ci.toml into {DIR}/ (the first run needs network): "
            f"{str(detail).strip()}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
