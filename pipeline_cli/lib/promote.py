"""`data promote-export`: may an Alpamayo export run go into models/alpasim/alpamayo-edge/<run>/, and its plan. The
rules are export_check.py's promote_plan, which bin/promote-export.sh runs too before it copies with the operator's
credentials (no role writes models/alpasim/), so all callers refuse alike (docs/design/alpamayo-export.md D7)."""

from __future__ import annotations

from pipeline_cli.core import repo
from pipeline_cli.core.errors import BadKey

EXC = repo.load("scripts/alpamayo_export/export_check.py")
LAUNCHER = "bin/promote-export.sh"
# Shown in the UI: only the operator's credentials write models/alpasim/
WRITES = "writes models/alpasim/ with your credentials: no role writes there"


def check_run_id(run_id: str) -> str:
    """The run ID, or BadKey before any AWS call."""
    if not isinstance(run_id, str) or not repo.layout().RUN_ID_RE.fullmatch(run_id):
        raise BadKey(f"RUN_ID {str(run_id)[:80]!r}: the RUN_ID of a launch alpamayo-export run (a ULID)")
    return run_id


def state(reader, run_id: str) -> dict:
    """{run_id, folder, ok, promoted, reasons, plan}. An unreadable listing raises: it never counts as empty. plan is
    there whenever the wheel reads, also with reasons, so a promoted run still shows its destination."""
    check_run_id(run_id)
    bucket = reader.bucket_or_404("gpu")
    src = reader.run_base("gpu", "alpamayo-export", run_id)
    summary, export = reader.read_json("gpu", src + "summary.json"), reader.read_json("gpu", src + "export.json")
    r = reader.aws.client("s3", "gpu").list_objects_v2(
        Bucket=bucket, Prefix=f"{EXC.PLUGIN_PREFIX}/{run_id}/", MaxKeys=1
    )
    existing = len(r.get("Contents") or [])
    plan, reasons = EXC.promote_plan(summary, export, run_id, bucket, existing, src)
    return {
        "run_id": run_id,
        "folder": src,
        "ok": not reasons,
        "promoted": existing > 0,
        "reasons": reasons,
        "plan": plan,
    }
