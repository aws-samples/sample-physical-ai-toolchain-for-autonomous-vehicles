"""Snapshot regression test for SimulationStack CFN template (Phase 7b Step 7)."""
import json
import os
from pathlib import Path

from .test_simulation_stack import _make_template

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
SNAPSHOT_PATH = SNAPSHOT_DIR / "idp-alpasim.template.json"
ACTUAL_PATH = SNAPSHOT_DIR / "idp-alpasim.template.actual.json"
# Category N (req 2.14/2.16) added the dedicated AccessLogsBucket, which contributes
# 3 resources: the AWS::S3::Bucket, its Custom::S3AutoDeleteObjects resource, and its
# AWS::S3::BucketPolicy (auto-delete + log-delivery statements). The shared auto-delete
# provider Lambda/role already existed for input/output, so they are not duplicated.
# 20 (pre-N) + 3 = 23. Confirm by regenerating: `UPDATE_SNAPSHOTS=1 pytest tests/test_snapshot.py`.
EXPECTED_RESOURCE_COUNT = 23


def _canonicalize(tpl: dict) -> str:
    return json.dumps(tpl, indent=2, sort_keys=True) + "\n"


def test_snapshot_matches_synthesized_template():
    """Synthesize fresh and compare to committed snapshot.

    Set UPDATE_SNAPSHOTS=1 to regenerate.
    """
    tpl = _make_template().to_json()
    rendered = _canonicalize(tpl)

    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_PATH.write_text(rendered)
        if ACTUAL_PATH.exists():
            ACTUAL_PATH.unlink()
        return

    assert SNAPSHOT_PATH.exists(), (
        f"Snapshot missing: {SNAPSHOT_PATH}. Run "
        f"`UPDATE_SNAPSHOTS=1 pytest tests/test_snapshot.py` to create it."
    )
    expected = SNAPSHOT_PATH.read_text()
    if rendered != expected:
        ACTUAL_PATH.write_text(rendered)
        raise AssertionError(
            "Synthesized template diverged from snapshot.\n"
            f"  Diff:    diff -u {SNAPSHOT_PATH.relative_to(SNAPSHOT_DIR.parent.parent)} "
            f"{ACTUAL_PATH.relative_to(SNAPSHOT_DIR.parent.parent)}\n"
            "  Refresh: UPDATE_SNAPSHOTS=1 pytest tests/test_snapshot.py"
        )


def test_snapshot_resource_count():
    """Pin the total resource count to catch accidental additions/removals."""
    assert SNAPSHOT_PATH.exists(), "Run UPDATE_SNAPSHOTS=1 first."
    tpl = json.loads(SNAPSHOT_PATH.read_text())
    count = len(tpl.get("Resources", {}))
    assert count == EXPECTED_RESOURCE_COUNT, (
        f"Resource count {count} != pinned {EXPECTED_RESOURCE_COUNT}. "
        f"If intentional, update EXPECTED_RESOURCE_COUNT in test_snapshot.py."
    )
