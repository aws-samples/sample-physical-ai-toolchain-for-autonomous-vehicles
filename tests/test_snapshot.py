"""CloudFormation snapshots of PhysicalAiAutoBase and PhysicalAiAutoDesktop, so a change is reviewed on purpose.
Asset hashes and CDKMetadata are normalised away, so an edit of scripts/ does not change the snapshot.
After an intended change: UPDATE_SNAPSHOTS=1 make test, then review the diff.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from stacks.solution_adoption_metrics import SOLUTION_ADOPTION_ID

SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
SNAPSHOT_STACKS = ["PhysicalAiAutoBase", "PhysicalAiAutoDesktop"]
_HASH = re.compile(r"\b[0-9a-f]{64}\b")


def normalise(template: dict) -> dict:
    # a new Solution Adoption ID needs no new snapshot
    text = json.dumps(template).replace(SOLUTION_ADOPTION_ID, "<SOLUTION_ADOPTION_ID>")
    t = json.loads(_HASH.sub("<ASSET_HASH>", text))
    t.get("Resources", {}).pop("CDKMetadata", None)
    t.get("Conditions", {}).pop("CDKMetadataAvailable", None)
    if not t.get("Conditions"):
        t.pop("Conditions", None)
    return t


@pytest.mark.parametrize("stack", SNAPSHOT_STACKS)
def test_snapshot(default_asm, stack):
    path = SNAPSHOT_DIR / f"{stack}.json"
    got = normalise(default_asm.templates[stack])
    if os.environ.get("UPDATE_SNAPSHOTS") == "1" or not path.exists():
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
        if os.environ.get("UPDATE_SNAPSHOTS") != "1":
            pytest.fail(f"snapshot {path.name} was missing and has been written; review and commit it")
        return
    want = json.loads(path.read_text())
    if got != want:
        changed = sorted(
            k
            for k in set(got["Resources"]) | set(want["Resources"])
            if got["Resources"].get(k) != want["Resources"].get(k)
        )
        pytest.fail(
            f"{stack} template changed (resources: {changed[:20]}). If intended, run "
            f"UPDATE_SNAPSHOTS=1 make test and review the diff."
        )
