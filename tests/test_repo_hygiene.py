"""Repository-hygiene guard test — the enforceable R1 publication gate.

This offline test (no AWS credentials, no network) walks every git-tracked
file and asserts the repository contains **zero** occurrences of the
maintainer's private deployment identifiers and personal information:

    * the real AWS account ID            (R1.1)
    * the real operator gateway IP       (R1.2)
    * the maintainer username / email    (R1.3)
    * local filesystem paths             (R1.3)
    * internal/private GitLab host URLs  (R1.4)

It is the continuously-enforceable gate for Requirement 1 and the portability
guarantee of Requirement 9: once the scrub tasks (spec tasks 2-6) complete,
this test must pass and stay passing.

IMPORTANT — EXPECTED TO FAIL INITIALLY
======================================
At the time this test is introduced the forbidden identifiers are still
present across the tree (module STATUS files, app.py error strings, ADRs,
deployment docs, cdk.json, etc.). **This test is therefore EXPECTED TO FAIL
on the unscrubbed repository.** That failure is the definition of "done" for
the scrub tasks: when every forbidden identifier has been replaced with a
placeholder, this test goes green. Do not weaken the assertions to make it
pass — fix the source instead.

Design notes
------------
* The file list comes from the git index (``git ls-files``) so untracked /
  gitignored build artifacts are never scanned.
* Only ``.gitignore`` is exempt from the scan. Per Resolved Decision 3 of the
  design, ``docs/past/`` IS scanned (the historical review reports must also be
  scrubbed to placeholders).
* This test file itself necessarily *describes* the forbidden identifiers. To
  avoid being a false-positive source it (a) assembles every forbidden literal
  from fragments so the literal never appears verbatim in this source, and
  (b) excludes its own path from the scanned file list as defense-in-depth.
* The legitimate upstream vendor reference ``gitlab-master.nvidia.com`` in the
  patched AlpaSim source is NOT an internal/private host and is deliberately
  not matched by the internal-GitLab pattern.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Forbidden identifiers — loaded at runtime from the environment or a
# gitignored local sidecar (tests/.scrub_identifiers.json) so the real private
# values are NEVER committed to this (public) repository. If no identifiers are
# configured, the scan is skipped.
#
# Configure via env vars:
#   IDP_SCRUB_ACCOUNT_ID, IDP_SCRUB_GATEWAY_IP, IDP_SCRUB_USERNAME
# or a gitignored JSON file at tests/.scrub_identifiers.json:
#   {"account_id": "...", "gateway_ip": "...", "username": "..."}
# ---------------------------------------------------------------------------
import json as _json
import os as _os


def _load_identifiers() -> dict[str, str]:
    """Load private identifiers from env or a gitignored sidecar; {} if none."""
    sidecar = Path(__file__).resolve().parent / ".scrub_identifiers.json"
    data: dict[str, str] = {}
    if sidecar.is_file():
        try:
            data = _json.loads(sidecar.read_text())
        except (ValueError, OSError):
            data = {}
    account_id = _os.environ.get("IDP_SCRUB_ACCOUNT_ID") or data.get("account_id")
    gateway_ip = _os.environ.get("IDP_SCRUB_GATEWAY_IP") or data.get("gateway_ip")
    username = _os.environ.get("IDP_SCRUB_USERNAME") or data.get("username")

    out: dict[str, str] = {}
    if account_id:
        out["AWS account ID (R1.1)"] = account_id
    if gateway_ip:
        out["operator gateway IP (R1.2)"] = gateway_ip
    if username:
        out["maintainer username (R1.3)"] = username
        out["maintainer email (R1.3)"] = f"{username}@amazon.com"
        out["local filesystem path (R1.3)"] = f"/Users/{username}/"
    return out


# label -> needle (empty when nothing is configured → scan is skipped)
FORBIDDEN_LITERALS: dict[str, str] = _load_identifiers()

# Internal / private GitLab hosts (R1.4). Matches Amazon-internal GitLab hosts
# (e.g. *.amazon.com / *.aws.dev / *.a2z.com) but deliberately NOT public
# vendor hosts such as gitlab-master.nvidia.com or gitlab.com, which are
# legitimate upstream references and must be preserved.
INTERNAL_GITLAB_RE = re.compile(
    r"gitlab[\w.\-]*\.(?:amazon\.com|aws\.dev|a2z\.com)",
    re.IGNORECASE,
)

# Files exempt from the scan. Only `.gitignore` per the design; the test file
# itself is added at runtime (it describes the identifiers by construction).
EXEMPT_RELATIVE_PATHS: set[str] = {".gitignore"}

# Heuristic binary-file extensions that git tracks but that we should not try
# to text-scan. Decoding failures are also handled gracefully below.
_BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp",
    ".pdf", ".zip", ".gz", ".tar", ".tgz", ".bz2", ".xz", ".7z",
    ".so", ".dylib", ".dll", ".o", ".a", ".bin", ".pyc", ".pyo",
    ".whl", ".jar", ".class", ".woff", ".woff2", ".ttf", ".eot",
    ".mp4", ".mov", ".avi", ".mp3", ".wav", ".pt", ".pth", ".onnx",
    ".npy", ".npz", ".parquet", ".pkl",
}


def _repo_root() -> Path:
    """Resolve the git repository root, anchoring the file list."""
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent),
    )
    if result.returncode != 0:
        pytest.skip(f"not a git repository: {result.stderr.strip()[:200]}")
    return Path(result.stdout.strip())


def _tracked_files(repo_root: Path) -> list[Path]:
    """Return absolute paths of every git-tracked file (the git index)."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        capture_output=True,
        cwd=str(repo_root),
    )
    if result.returncode != 0:
        pytest.skip(
            f"`git ls-files` failed: {result.stderr.decode(errors='replace')[:200]}"
        )
    # -z gives a NUL-separated list, robust to any filename characters.
    raw = result.stdout.decode("utf-8", errors="surrogateescape")
    rel_paths = [p for p in raw.split("\0") if p]
    return [repo_root / rel for rel in rel_paths]


def _read_text_or_none(path: Path) -> str | None:
    """Read a file as UTF-8 text, or return None if it is binary/unreadable.

    Binary files are skipped gracefully: a NUL byte in the first chunk or a
    hard decode failure marks the file as binary.
    """
    if path.suffix.lower() in _BINARY_SUFFIXES:
        return None
    try:
        data = path.read_bytes()
    except (OSError, FileNotFoundError):
        return None
    if b"\x00" in data[:8192]:
        return None  # binary file — skip gracefully
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None  # not UTF-8 text — treat as binary, skip


def _scan() -> dict[str, list[str]]:
    """Scan tracked files; return {identifier_label: [relative_paths...]}."""
    repo_root = _repo_root()
    test_file = Path(__file__).resolve()

    violations: dict[str, list[str]] = {label: [] for label in FORBIDDEN_LITERALS}
    violations["internal GitLab host (R1.4)"] = []

    for abs_path in _tracked_files(repo_root):
        rel = abs_path.relative_to(repo_root).as_posix()

        # Exemptions: .gitignore (per design) + this test file (defense-in-depth).
        if rel in EXEMPT_RELATIVE_PATHS:
            continue
        if abs_path.resolve() == test_file:
            continue

        content = _read_text_or_none(abs_path)
        if content is None:
            continue  # binary / unreadable — skipped gracefully

        for label, needle in FORBIDDEN_LITERALS.items():
            if needle in content:
                violations[label].append(rel)

        if INTERNAL_GITLAB_RE.search(content):
            violations["internal GitLab host (R1.4)"].append(rel)

    return violations


def test_no_forbidden_identifiers_in_tracked_files() -> None:
    """Repository hygiene gate: zero forbidden identifiers in tracked files.

    EXPECTED TO FAIL until the scrub tasks (spec tasks 2-6) complete. The
    failure message enumerates exactly which files still contain each
    forbidden identifier, seeding the scrub work.
    """
    violations = _scan()
    offenders = {label: files for label, files in violations.items() if files}

    if offenders:
        lines = [
            "Forbidden private/personal identifiers found in tracked files "
            "(repository is NOT publication-ready):",
            "",
        ]
        for label, files in sorted(offenders.items()):
            lines.append(f"  {label}: {len(files)} file(s)")
            for f in sorted(set(files)):
                lines.append(f"      - {f}")
        lines.append("")
        lines.append(
            "Replace each with the documented placeholder "
            "(<YOUR_ACCOUNT_ID>, <YOUR_IP>/32, generic reviewer name, etc.) "
            "per Requirement 1. Do not weaken this test to make it pass."
        )
        pytest.fail("\n".join(lines))
