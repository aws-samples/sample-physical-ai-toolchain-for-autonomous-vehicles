"""The account checks, read-only bin/lib/checks.sh scripts (tests/test_scripts.py READ_ONLY_SCRIPTS). Exit code: 0 no
FAIL, 10 everything skipped, 4 a FAIL, 2 a precondition missing, 1 a wrong call."""

from __future__ import annotations

SCRIPTS = {"setup": "bin/setup.sh", "preflight": "bin/preflight.sh", "status": "bin/status.sh", "smoke": "bin/smoke.sh"}
