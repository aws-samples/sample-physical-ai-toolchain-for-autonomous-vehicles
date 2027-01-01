"""`dev test --changed`: the test files for the changed paths, with their reasons. Simple on purpose (no import graph):
a test file runs itself, a file runs the tests that name its path, module or unique file name (rule 2), an area adds
its checks, and SAFETY always runs. A path that nothing covers is `uncovered`."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from pipeline_cli.core import runner
from pipeline_cli.core.errors import BadKey

CONFTEST = "tests/conftest.py"
# Fast checks that any change can break: secrets, account IDs and licence records in the tracked files,
# and the commands that the skills and AGENTS.md write
SAFETY = ("tests/test_repo_hygiene.py", "tests/test_cli_skills.py")
SYNTH = (
    "tests/test_synth.py",
    "tests/test_iam_least_privilege.py",
    "tests/test_hardening.py",
    "tests/test_snapshot.py",
)
PINS = ("tests/test_pins.py", "tests/test_cli_pins.py", "tests/test_dependabot.py")
CLI = ("tests/test_cli_core.py", "tests/test_cli_safety.py", "tests/test_agent_guard.py")
# They read tests/runners.py, which holds every .sh under scripts/ and containers/
SCRIPTS = (
    "tests/test_run_manifest.py",
    "tests/test_scripts.py",
    "tests/test_iam_least_privilege.py",
    "tests/test_pins.py",
    "tests/test_spot_resume.py",
)
# The library under the UI (test_cli_dev.py keeps it equal to tests/helpers.py UI_LIB). The UI tests read it through
# their `ui` namespace, so most name none of it
UI_LIB = tuple(
    f"pipeline_cli/{m}.py"
    for m in (
        "core/errors",
        "core/mask",
        "core/prefixes",
        "lib/store",
        "lib/sfn",
        "lib/runs",
        "lib/jobs",
        "lib/cache",
        "lib/desktop",
        "lib/reader",
    )
)
# (area, path patterns, the checks it adds). In fnmatch "*" also matches "/"
AREAS = (
    ("the CDK app", ("app.py", "cdk.json", "pai.example.toml", "stacks/*"), SYNTH),
    ("the pins", ("pins/*",), PINS + SYNTH),
    ("the requirement files", ("requirements.txt", "requirements-dev.txt", "pyproject.toml"), PINS),
    ("the CLI", ("pipeline_cli/*",), CLI),
    # tests/helpers.py builds the UI's module paths from their names, so no test names them whole
    ("the UI", ("pipeline_cli/ui/*", "bin/pipeline-ui/*", *UI_LIB), ("tests/test_pipeline_ui*.py",)),
    ("the shell scripts", ("scripts/*.sh", "containers/*.sh"), SCRIPTS),
    ("the docs", ("*.md", "docs/*"), ("tests/test_diagram_stacks.py",)),
    (
        "the agent files",
        (".agents/*", ".claude/*", ".codex/*", ".kiro/*", "AGENTS.md"),
        ("tests/test_kiro.py", "tests/test_codex_skills.py"),
    ),
    ("the snapshots", ("tests/snapshots/*",), ("tests/test_snapshot.py",)),
)
# Each test file runs on one worker, so the longest files set the time. Four workers stay within a laptop's memory
WORKERS = 4
# A few small files lose less than a second to the start of the workers, a synth or desktop test file gains minutes
PARALLEL_FROM = 2


@dataclass(frozen=True)
class Selection:
    changed: list[str]
    tests: dict[str, dict[str, list[str]]]  # test file (in path order) -> rule -> the changed paths it applies to
    uncovered: list[str]  # only the safety set covers them


def _git(root: Path, *args: str) -> list[str]:
    r = runner.capture(["git", "-C", str(root), *args], timeout=60)
    if r.returncode != 0:
        raise BadKey(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip() or f'exit {r.returncode}'}")
    return [p for p in r.stdout.split("\0") if p]


def changed_paths(root: Path, base: str | None = None) -> list[str]:
    """The uncommitted and untracked files, and with base the files of git diff base...HEAD."""
    if base is not None and (
        not base
        or base.startswith("-")
        or runner.capture(
            ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"], timeout=60
        ).returncode
    ):
        raise BadKey(f"--base {base!r}: no such git revision (give a branch, a tag or a commit)")
    paths = set(_git(root, "diff", "--name-only", "--no-renames", "-z", "HEAD"))
    paths |= set(_git(root, "ls-files", "-z", "--others", "--exclude-standard"))
    if base is not None:
        paths |= set(_git(root, "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"))
    return sorted(paths)


def _names(path: str, unique: bool) -> list[re.Pattern]:
    """The ways in which a test file names path (rule 2); unique: no other file has its file name."""
    p = PurePosixPath(path)
    out = [r"(?<![\w./-])" + re.escape(path) + r"(?!\w)"]
    if p.suffix == ".py":
        parts = list(p.with_suffix("").parts)
        if len(parts) == 2 and parts[0] == "tests":  # a helper next to the tests: tests/ is on sys.path
            out += [rf"\bimport\s+{parts[1]}\b", rf"\bfrom\s+{parts[1]}\s+import\b"]
        else:
            parts = parts[:-1] if parts[-1] == "__init__" else parts
            if len(parts) > 1 and all(x.isidentifier() for x in parts):
                pkg, mod = ".".join(parts[:-1]), parts[-1]
                out += [
                    r"(?<![\w.])" + re.escape(f"{pkg}.{mod}") + r"(?!\w)",
                    rf"\bfrom\s+{re.escape(pkg)}\s+import\s+[\w\s,()]*?\b{mod}\b",
                ]
    if unique:
        out.append(r"(?<![\w.-])" + re.escape(p.name) + r"(?!\w)")
    return [re.compile(x) for x in out]


def select(root: Path, changed: Iterable[str]) -> Selection:
    """The test files of root's tests/ that the rules select for the changed paths."""
    changed = sorted(set(changed))
    texts = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8", errors="replace")
        for p in sorted((root / "tests").glob("test_*.py"))
    }
    # A deleted file is not on disk, so its name stays unique (rule 2)
    files = {
        p for p in _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard") if (root / p).is_file()
    }
    counts = Counter(PurePosixPath(p).name for p in files)
    tests: dict[str, dict[str, list[str]]] = {}
    uncovered = []
    for path in changed:
        if path == CONFTEST:
            hits = dict.fromkeys(texts, "uses")
        else:
            others = counts[PurePosixPath(path).name] - (path in files)
            found = _names(path, unique=not others)
            hits = {path: "changed"} if path in texts else {}
            hits.update(
                {t: "names" for t, text in texts.items() if t not in hits and any(n.search(text) for n in found)}
            )
        for area, holds, checks in AREAS:
            if any(fnmatchcase(path, p) for p in holds):
                hits.update({t: area + ":" for t in texts if t not in hits and any(fnmatchcase(t, c) for c in checks)})
        for t, rule in hits.items():
            tests.setdefault(t, {}).setdefault(rule, []).append(path)
        if not hits:
            uncovered.append(path)
    if changed:
        for t in SAFETY:
            if t in texts:
                tests.setdefault(t, {}).setdefault("safety set", [])
    return Selection(changed, dict(sorted(tests.items())), uncovered)


def workers(files: int) -> int:
    """One worker per file, at most WORKERS. 0 (one process) below PARALLEL_FROM files."""
    return min(files, WORKERS) if files >= PARALLEL_FROM else 0


def parallel(files: int) -> tuple[str, ...]:
    """The pytest-xdist options, none for one process. A later -n 2 or -n 0 sets the count."""
    most = workers(files)
    return ("-n", "auto", "--maxprocesses", str(most), "--dist", "loadfile") if most else ()
