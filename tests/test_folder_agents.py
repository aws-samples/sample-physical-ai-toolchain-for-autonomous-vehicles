"""The folder guides (<folder>/AGENTS.md): Claude Code loads each through its CLAUDE.md, and Codex reads the root and
any one guide whole within one byte budget. Offline."""

from __future__ import annotations

import subprocess

import cfn
from helpers import source_tree_args

ROOT = cfn.REPO_ROOT
SHIM = "@AGENTS.md\n"  # all of each CLAUDE.md: the guidance is in AGENTS.md
CODEX_BUDGET = 32768  # Codex's project_doc_max_bytes default, shared from the root to a folder


def _files(name: str) -> list[str]:
    """Tracked or addable files called `name`, as repository paths."""
    r = subprocess.run(
        ["git", *source_tree_args(), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", f"*{name}"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    return sorted({p for p in r.stdout.decode().split("\0") if p.rsplit("/", 1)[-1] == name and (ROOT / p).is_file()})


def _guides() -> list[str]:
    return [p for p in _files("AGENTS.md") if "/" in p]


def test_each_folder_guide_has_its_claude_shim_and_its_root_entry():
    root = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    shims = _files("CLAUDE.md")
    assert _guides(), "no folder guide"
    for guide in _guides():
        assert guide.removesuffix("AGENTS.md") + "CLAUDE.md" in shims, f"{guide} has no CLAUDE.md next to it"
        assert guide in root, f"{guide} is missing from the root AGENTS.md"
    for shim in shims:
        assert (ROOT / shim).read_text(encoding="utf-8") == SHIM, f"{shim} must hold only {SHIM!r}"
        assert (ROOT / shim).with_name("AGENTS.md").is_file(), f"{shim} has no AGENTS.md next to it"


def test_codex_reads_the_root_and_the_largest_folder_guide_whole():
    # Codex joins the files with a blank line and drops what passes the budget, without a warning
    root = len((ROOT / "AGENTS.md").read_bytes())
    largest = max((len((ROOT / g).read_bytes()) for g in _guides()), default=0)
    assert root + 2 + largest <= CODEX_BUDGET, (root, largest)
