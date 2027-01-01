"""The operator CLI: it plans by default and starts with --yes (docs/design/pai-cli.md)."""

import sys

# Runs before any 3.12 module is parsed: one line, not a SyntaxError (so no f-string here)
if sys.version_info < (3, 12):
    raise SystemExit(
        "pai needs Python 3.12 or newer (this is %s): `make bootstrap` makes .venv with the pinned "
        "Python (PYTHON_VERSION, pins/ci.toml)" % ".".join(map(str, sys.version_info[:3]))
    )
