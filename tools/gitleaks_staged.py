#!/usr/bin/env python3
"""The gitleaks pre-commit hook: a secrets scan of the staged changes with the operator's own gitleaks.

Without gitleaks it exits 0: the secrets workflow scans every pull request. It ignores `gitleaks:allow` comments and
reads the base branch's allowlists.
Standard library and Python 3.8 syntax only, so any contributor's python3 runs it.
"""

import shutil
import subprocess
import sys

NOTE = (
    "gitleaks is not installed, so the local secret scan is skipped; the secrets workflow scans every pull "
    "request. To install it, use your package manager or the release binary from "
    "https://github.com/gitleaks/gitleaks/releases"
)


def main() -> int:
    if shutil.which("gitleaks") is None:
        print(NOTE)
        return 0
    return subprocess.run(
        ["gitleaks", "git", "--pre-commit", "--redact", "--staged", "--verbose", "--config", ".gitleaks.toml"],
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
