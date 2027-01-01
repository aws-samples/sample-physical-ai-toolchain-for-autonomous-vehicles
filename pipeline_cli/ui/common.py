"""What the UI's modules share: the repository modules that they load, text patterns and command helpers."""

from __future__ import annotations

import functools
import os
import re
import shlex
from pathlib import Path

from pipeline_cli.core import hints, kinds, repo

ROOT = Path(__file__).resolve().parents[2]
# The same copy of each stdlib-only repo module that the CLI loads (no folder stays on sys.path)
stages = repo.stages()
pins = repo.load("stacks/pins.py")  # HF_GATED (the HF licence pages of the Checks fixes); constants only

# The name rules (rig.DRIVE_ID, RUN_ID, SENSOR_ID). The UI never calls its conversion and job functions
NC = repo.load("containers/recording/ncore_convert.py")
# The result.json checks of `pipeline run --search-run`: the UI uses only whether they pass
SG = repo.load("bin/lib/search_generate.py")
# search query's input checks and limits. The UI never runs the query
QS = repo.load("containers/search/query.py", ("containers/search", "containers/search_tags"))
layout = repo.layout()


def step_word(stage: str) -> str:
    return stages.STAGES[stage]["step"]


_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_VALUE_CTRL = re.compile(r"[\x00-\x1f\x7f]")

# R-CONF: the line in place of the AlpaSim result lines that a run's log withholds (lib.follow.WITHHELD for the page).
# A run without run.json counts as confidential, so a running launch shows it for an operator's run too (flywheel-ops
# D9)
WITHHELD = (
    "[result lines withheld: the run is on PhysicalAI-AV data, or its sources do not read, or it has no run.json yet; "
    "Results on the run's page show them]"
)
# The same for alpasim-drive on a confidential scene: a drive is not a run, so its results stay on the desktop
DRIVE_WITHHELD = (
    "[result lines withheld: the scene is on PhysicalAI-AV data, or its sources do not read; the drive's results stay "
    "on the desktop]"
)


def _inputs(doc) -> list:
    """run.json inputs, or [] unless a list (containers write them too)."""
    v = doc.get("inputs") if isinstance(doc, dict) else None
    return v if isinstance(v, list) else []


def run_folder_of(key) -> dict | None:
    """The run folder that a key starts with (layout.parse_run_folder), else None."""
    if not isinstance(key, str):
        return None
    return next((got for got in (layout.parse_run_folder(b, key) for b in layout.BUCKETS) if got), None)


def run_of_uri(uri, stage: str | None = None) -> dict | None:
    """run_folder_of() for the key of an s3:// URI; given stage, None for a run of another stage."""
    m = re.fullmatch(r"s3://[^/]+/(runs/.+)", uri) if isinstance(uri, str) else None
    got = run_folder_of(m.group(1)) if m else None
    return got if got and stage in (None, got["stage"]) else None


_REGION_PAT = r"[a-z]{2}(?:-gov)?-[a-z]+-\d"

# The UI's profile (a name, not a secret): a copied command gets it, so that it runs as the same account in another
# terminal. Other shapes are left off
_PROFILE = re.compile(r"^[A-Za-z0-9._@+-]{1,64}$")
_AWS_TOOL = re.compile(r"^(aws|npx) ")


def aws_profile() -> str:
    p = os.environ.get("AWS_PROFILE", "")
    return p if _PROFILE.match(p) else ""


@functools.cache
def _aws_paths() -> frozenset[tuple[str, ...]]:
    """The CLI's commands that take --region and --profile (AWS_KINDS)."""
    from pipeline_cli.cli import root

    return frozenset(p for p, c in kinds.walk(root) if getattr(c, "kind", None) in kinds.AWS_KINDS)


def aws_paths() -> list[str]:
    """The command paths that take --region and --profile, for the page's withFlags (CONFIG.aws_paths)."""
    return sorted(" ".join(p) for p in _aws_paths())


def as_profile(cmd: str, profile: str) -> str:
    """The command with the profile: --profile after a CLI command that calls AWS, AWS_PROFILE= before aws, npx and
    their $(aws …). Other commands stay as they are."""
    if not profile:
        return cmd
    if cmd.startswith(hints.prog() + " "):
        try:
            words = shlex.split(cmd[len(hints.prog()) + 1 :])
        except ValueError:
            return cmd
        takes = any(tuple(words[:n]) in _aws_paths() for n in (1, 2, 3))
        return f"{cmd} --profile {profile}" if takes and "--profile" not in words else cmd
    if not _AWS_TOOL.match(cmd):
        return cmd
    return f"AWS_PROFILE={profile} " + cmd.replace("$(aws ", f"$(AWS_PROFILE={profile} aws ")
